"""Ray Data implementation of the InferenceExecutor contract."""

from __future__ import annotations

import logging
import sys
from typing import Any, ClassVar, Literal, TypedDict

from tributo._common.cpu_io import cpu_io_scope
from tributo._common.logging import active_logging_policy
from tributo._common.reporting.session import current_policy
from tributo.data import IngestionPlanReceipt, WriteError
from tributo.data.ingestion import _failure_diagnostic
from tributo.exceptions import ResultMaterializationError
from tributo.inference._result_schema import result_schema_scope
from tributo.inference.contracts import (
    BoundResultSink,
    FailureDiagnostic,
    InferenceResult,
    PredictorReference,
    PreparedInferencePlan,
    PreparedModelProvenance,
    ResolvedInference,
    ResultSink,
    ResultSinkReceipt,
    ResultSinkRequest,
)
from tributo.inference.input_resolver import (
    IngestionGatewayInputResolver,
    InputResolverPort,
    OpenedInferenceInput,
)
from tributo.inference.kernel import (
    KernelBatchPredictor,
    ModelKernelProvider,
    PredictionKernelFactory,
)
from tributo.util.annotations import PublicAPI

logger = logging.getLogger(__name__)


@PublicAPI(stability="alpha")
class RayMapBatchesExecutor:
    """Execute a pinned inference plan with resident Ray Data actors."""

    api_version: ClassVar[int] = 1
    executor_id: ClassVar[str] = "ray-map-batches-v1"
    supports_cpu_io: ClassVar[bool] = True

    def __init__(
        self,
        input_resolver: InputResolverPort | None = None,
        *,
        kernel_provider: ModelKernelProvider | None = None,
        kernel_factory: PredictionKernelFactory | None = None,
    ) -> None:
        self._inputs = input_resolver or IngestionGatewayInputResolver()
        self._has_explicit_input_resolver = (
            self._inputs is input_resolver
            and type(self._inputs) is not IngestionGatewayInputResolver
        )
        self._kernel_provider = kernel_provider
        self._kernel_factory = kernel_factory

    def execute(
        self,
        plan: ResolvedInference,
        sink: ResultSink,
        *,
        passthrough_exceptions: bool = False,
    ) -> InferenceResult:
        """Compatibility facade that opens data before core execution."""
        bound_sink = _RequestBoundResultSink(sink, plan.result_sink)
        if passthrough_exceptions:
            return self.execute_bound(plan, bound_sink, passthrough_exceptions=True)
        return self.execute_bound(plan, bound_sink)

    def execute_bound(
        self,
        plan: ResolvedInference,
        sink: BoundResultSink,
        *,
        passthrough_exceptions: bool = False,
    ) -> InferenceResult:
        """Open data through the compatibility port and execute a bound sink."""
        return self._execute_bound(
            plan,
            sink,
            passthrough_exceptions=passthrough_exceptions,
            explicit_sink=True,
        )

    def _execute_bound(
        self,
        plan: ResolvedInference,
        sink: BoundResultSink,
        *,
        passthrough_exceptions: bool,
        explicit_sink: bool,
    ) -> InferenceResult:
        plan, prepared, kernel_factory = self._prepare_compatibility_execution(
            plan, sink
        )
        passthrough_input = passthrough_exceptions and self._has_explicit_input_resolver
        if plan.execution.cpu_io is not None and self._has_explicit_input_resolver:
            if not getattr(self._inputs, "supports_cpu_io", False):
                raise ValueError("Inference input resolver does not support CPU I/O")
        try:
            with cpu_io_scope(plan.execution.cpu_io):
                opened = self._inputs.open(plan.input)
        except Exception as exc:
            if _should_passthrough(exc, enabled=passthrough_input):
                raise
            diagnostic = _failure_diagnostic(exc)
            if diagnostic is not None and diagnostic.missing_column is not None:
                try:
                    logger.error(
                        "Batch inference input is missing required column %r",
                        diagnostic.missing_column,
                    )
                except Exception:
                    # A caller's logging handler must preserve the inference result.
                    pass
            return _failed_result(prepared, phase="acquisition", exc=exc)
        return self._execute_opened(
            prepared,
            sink,
            opened,
            kernel_factory,
            passthrough_input=passthrough_input,
            passthrough_sink=passthrough_exceptions and explicit_sink,
        )

    def execute_prepared(
        self,
        plan: PreparedInferencePlan,
        sink: BoundResultSink,
        opened: OpenedInferenceInput,
        *,
        kernel_factory: PredictionKernelFactory | None = None,
        passthrough_exceptions: bool = False,
    ) -> InferenceResult:
        """Execute prepared data, kernel, and output ports without resolving them."""
        plan = self._validate_prepared_execution(plan, sink)
        effective_factory = kernel_factory or self._kernel_factory
        if effective_factory is None:
            raise ValueError("prepared execution requires an injected kernel_factory")
        return self._execute_opened(
            plan,
            sink,
            opened,
            effective_factory,
            passthrough_input=passthrough_exceptions,
            passthrough_sink=passthrough_exceptions,
        )

    def _prepare_compatibility_execution(
        self, plan: ResolvedInference, sink: BoundResultSink
    ) -> tuple[ResolvedInference, PreparedInferencePlan, PredictionKernelFactory]:
        # Rebuild the shallow-frozen transport before data access.  This
        # rejects post-resolution mutation of nested source/options mappings
        # and gives the executor an isolated, fully revalidated plan snapshot.
        plan = ResolvedInference.model_validate(plan.model_dump(mode="python"))
        prepared = prepared_inference_plan(plan)
        prepared = self._validate_prepared_execution(prepared, sink)
        kernel_factory = self._kernel_factory or (
            self._kernel_provider or _default_model_kernel_provider()
        ).prediction_factory(plan.model)
        return plan, prepared, kernel_factory

    def _validate_prepared_execution(
        self, plan: PreparedInferencePlan, sink: BoundResultSink
    ) -> PreparedInferencePlan:
        plan = PreparedInferencePlan.model_validate(plan.model_dump(mode="python"))
        if plan.execution.executor_id != self.executor_id:
            raise ValueError(
                f"Executor {self.executor_id!r} cannot execute "
                f"{plan.execution.executor_id!r}"
            )
        if sink.sink_id != plan.output_port_id:
            raise ValueError(
                f"ResultSink {sink.sink_id!r} cannot write {plan.output_port_id!r}"
            )
        if plan.execution.cpu_io is not None and not getattr(
            sink, "supports_cpu_io", False
        ):
            raise ValueError("Inference result sink does not support CPU I/O")
        return plan

    def _execute_opened(
        self,
        plan: PreparedInferencePlan,
        sink: BoundResultSink,
        opened: OpenedInferenceInput,
        kernel_factory: PredictionKernelFactory,
        *,
        passthrough_input: bool,
        passthrough_sink: bool,
    ) -> InferenceResult:
        """Build and materialize the Ray graph over a prepared input."""
        try:
            import ray.data

            if plan.execution.cpu_io is not None:
                prepare = getattr(kernel_factory, "prepare_cpu_io", None)
                if prepare is None:
                    raise ValueError(
                        "Prediction kernel does not support CPU I/O preparation"
                    )
                kernel_factory = prepare(plan.execution.cpu_io)
            constructor_options: dict[str, Any] = {
                "_logging_policy": active_logging_policy().serialize(),
                "preprocessing": plan.preprocessing,
            }
            policy = current_policy()
            if policy:
                constructor_options["_reporting_policy"] = policy
            predicted = opened.dataset.map_batches(
                KernelBatchPredictor,
                fn_constructor_args=(
                    kernel_factory,
                    plan.input_binding,
                    plan.output_binding,
                ),
                fn_constructor_kwargs=constructor_options,
                batch_format="numpy",
                batch_size=plan.execution.batch_size,
                compute=ray.data.ActorPoolStrategy(size=plan.execution.concurrency),
                num_cpus=plan.execution.num_cpus_per_actor,
                num_gpus=plan.execution.num_gpus_per_actor,
            )
        except Exception as exc:
            _cancel_safely(opened)
            if _should_passthrough(exc, enabled=passthrough_input):
                raise
            return _failed_result(
                plan,
                phase="execution",
                exc=exc,
                ingestion_receipt=opened.receipt,
            )

        try:
            with (
                cpu_io_scope(plan.execution.cpu_io),
                result_schema_scope(predicted, opened.dataset, plan),
            ):
                receipt = sink.write(
                    predicted,
                    run_id=plan.run_id,
                    plan_digest=plan.plan_digest,
                )
        except Exception as exc:
            _cancel_safely(opened)
            materialization_failed = isinstance(exc, ResultMaterializationError)
            # A gateway, materialization, or Ray transport error can still
            # hold details about work outside the explicit sink implementation.
            if (
                not materialization_failed
                and not isinstance(exc, WriteError)
                and _should_passthrough(exc, enabled=passthrough_sink)
            ):
                raise
            return _failed_result(
                plan,
                phase="materialization" if materialization_failed else "sink",
                exc=exc,
                ingestion_receipt=opened.receipt,
            )

        try:
            opened.close()
        except Exception as exc:
            logger.warning(
                "Inference input close failed after result commit (%s); "
                "preserving succeeded status",
                type(exc).__name__,
            )

        return InferenceResult(
            **_result_identity(plan, opened.receipt),
            ingestion_receipt=opened.receipt,
            sink_receipt=receipt,
            output_rows=receipt.rows_written,
            status="succeeded",
        )


def _should_passthrough(exc: Exception, *, enabled: bool) -> bool:
    if not enabled:
        return False
    # A trusted local resolver can fail before Ray is imported.
    ray_error = getattr(sys.modules.get("ray.exceptions"), "RayError", None)
    return not (isinstance(ray_error, type) and isinstance(exc, ray_error))


def _failed_result(
    plan: PreparedInferencePlan,
    *,
    phase: Literal["acquisition", "execution", "materialization", "sink"],
    exc: BaseException,
    ingestion_receipt: IngestionPlanReceipt | None = None,
    sink_receipt: ResultSinkReceipt | None = None,
) -> InferenceResult:
    return InferenceResult(
        **_result_identity(plan, ingestion_receipt),
        ingestion_receipt=ingestion_receipt,
        sink_receipt=sink_receipt,
        status="failed",
        retryable=False,
        failure=FailureDiagnostic(
            phase=phase,
            code=f"inference_{phase}_failed",
            error_type=getattr(exc, "source_error_type", None) or type(exc).__name__,
            retryable=False,
        ),
    )


class _RequestBoundResultSink:
    """Compatibility adapter binding one legacy ResultSink request."""

    api_version: ClassVar[int] = 1

    def __init__(self, sink: ResultSink, request: ResultSinkRequest) -> None:
        if sink.sink_id != request.sink_id:
            raise ValueError(
                f"ResultSink {sink.sink_id!r} cannot write {request.sink_id!r}"
            )
        self._sink = sink
        self._request = request
        self._sink_id = str(sink.sink_id)

    @property
    def sink_id(self) -> str:
        return self._sink_id

    @property
    def supports_cpu_io(self) -> bool:
        return bool(getattr(self._sink, "supports_cpu_io", False))

    def write(
        self,
        dataset: object,
        *,
        run_id: str,
        plan_digest: str,
    ) -> ResultSinkReceipt:
        return self._sink.write(
            dataset,
            self._request,
            run_id=run_id,
            plan_digest=plan_digest,
        )


class _ResultIdentity(TypedDict):
    run_id: str
    attempt_id: str
    submission_id: str
    parent_run_id: str | None
    plan_digest: str
    bundle_id: str | None
    manifest_sha256: str | None
    predictor_ref: str | None
    role: str
    flavor_id: str
    source_ref_id: str


def _result_identity(
    plan: PreparedInferencePlan,
    ingestion_receipt: IngestionPlanReceipt | None = None,
) -> _ResultIdentity:
    source_ref = plan.source_ref_id
    if ingestion_receipt is not None:
        source_ref = ingestion_receipt.source_ref
    return {
        "run_id": plan.run_id,
        "attempt_id": plan.attempt_id,
        "submission_id": plan.submission_id,
        "parent_run_id": plan.parent_run_id,
        "plan_digest": plan.plan_digest,
        "bundle_id": (
            plan.model_provenance.model_id
            if plan.model_provenance.kind == "bundle"
            else None
        ),
        "manifest_sha256": plan.model_provenance.version_digest,
        "predictor_ref": (
            plan.model_provenance.model_id
            if plan.model_provenance.kind == "predictor"
            else None
        ),
        "role": plan.model_provenance.role,
        "flavor_id": plan.model_provenance.runtime_id,
        "source_ref_id": source_ref,
    }


def _cancel_safely(opened: OpenedInferenceInput) -> None:
    try:
        opened.cancel()
    except Exception:
        # Preserve the primary execution failure. The ingestion implementation
        # owns cleanup diagnostics and must keep callbacks idempotent.
        pass


def _default_model_kernel_provider() -> ModelKernelProvider:
    """Resolve the compatibility provider through top-level composition."""
    from tributo.runtime import default_model_kernel_provider

    return default_model_kernel_provider()


@PublicAPI(stability="alpha")
def prepared_inference_plan(plan: ResolvedInference) -> PreparedInferencePlan:
    """Strip compatibility data/model/output requests from a resolved plan."""
    plan = ResolvedInference.model_validate(plan.model_dump(mode="python"))
    if isinstance(plan.model, PredictorReference):
        provenance = PreparedModelProvenance(
            kind="predictor",
            model_id=plan.model.factory,
            role="predictor",
            runtime_id="python-predictor",
        )
    else:
        provenance = PreparedModelProvenance(
            model_id=plan.model.bundle_ref.bundle_id,
            version_digest=plan.model.bundle_ref.manifest_sha256,
            role=plan.model.role,
            runtime_id=plan.model.flavor_id,
        )
    return PreparedInferencePlan(
        plan_digest=plan.plan_digest,
        model_provenance=provenance,
        source_ref_id=plan.input.descriptor.source_ref,
        output_port_id=plan.result_sink.sink_id,
        input_binding=plan.input_binding,
        preprocessing=plan.preprocessing,
        output_binding=plan.output_binding,
        output_signature=plan.output_signature,
        execution=plan.execution,
        run_id=plan.run_id,
        attempt_id=plan.attempt_id,
        submission_id=plan.submission_id,
        parent_run_id=plan.parent_run_id,
    )


__all__ = ["RayMapBatchesExecutor", "prepared_inference_plan"]
