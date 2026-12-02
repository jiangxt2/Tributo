"""Ray Data implementation of the InferenceExecutor contract."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, ClassVar, Literal, TypedDict

from tributo._common.logging import active_logging_policy
from tributo._common.reporting.session import current_policy
from tributo.data import (
    IngestionPlanReceipt,
    ProviderSourceConfig,
    RayReadTaskOptions,
    SqlSourceConfig,
)
from tributo.exceptions import ResultMaterializationError
from tributo.inference.contracts import (
    BoundResultSink,
    FailureDiagnostic,
    InferenceResult,
    PredictorReference,
    PreparedInferencePlan,
    PreparedModelProvenance,
    ResolvedInference,
    ResolvedInputSelection,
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

    def __init__(
        self,
        input_resolver: InputResolverPort | None = None,
        *,
        kernel_provider: ModelKernelProvider | None = None,
        kernel_factory: PredictionKernelFactory | None = None,
        on_input_prepared: Callable[[int, int], None] | None = None,
    ) -> None:
        self._inputs = input_resolver or IngestionGatewayInputResolver()
        self._kernel_provider = kernel_provider
        self._kernel_factory = kernel_factory
        self._on_input_prepared = on_input_prepared

    def execute(self, plan: ResolvedInference, sink: ResultSink) -> InferenceResult:
        """Compatibility facade that opens data before core execution."""
        return self.execute_bound(
            plan,
            _RequestBoundResultSink(sink, plan.result_sink),
        )

    def execute_bound(
        self,
        plan: ResolvedInference,
        sink: BoundResultSink,
    ) -> InferenceResult:
        """Open data through the compatibility port and execute a bound sink."""
        plan, prepared, kernel_factory = self._prepare_compatibility_execution(
            plan, sink
        )
        try:
            source_read_cpus = (
                _source_read_cpus(plan.input)
                if prepared.execution.materialization is not None
                else 1.0
            )
            opened = self._inputs.open(plan.input)
        except Exception as exc:
            return _failed_result(prepared, phase="acquisition", exc=exc)
        return self._execute_opened(
            prepared, sink, opened, kernel_factory, source_read_cpus=source_read_cpus
        )

    def execute_prepared(
        self,
        plan: PreparedInferencePlan,
        sink: BoundResultSink,
        opened: OpenedInferenceInput,
        *,
        kernel_factory: PredictionKernelFactory | None = None,
    ) -> InferenceResult:
        """Execute prepared data, kernel, and output ports without resolving them."""
        plan = self._validate_prepared_execution(plan, sink)
        effective_factory = kernel_factory or self._kernel_factory
        if effective_factory is None:
            raise ValueError("prepared execution requires an injected kernel_factory")
        return self._execute_opened(plan, sink, opened, effective_factory)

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
        return plan

    def _execute_opened(
        self,
        plan: PreparedInferencePlan,
        sink: BoundResultSink,
        opened: OpenedInferenceInput,
        kernel_factory: PredictionKernelFactory,
        *,
        source_read_cpus: float = 1.0,
    ) -> InferenceResult:
        """Build and materialize the Ray graph over a prepared input."""
        prepared_workers = None
        phase: Literal["execution", "materialization", "sink"] = "execution"
        try:
            import ray.data

            constructor_options: dict[str, Any] = {
                "_logging_policy": active_logging_policy().serialize(),
                "preprocessing": plan.preprocessing,
            }
            policy = current_policy()
            if policy:
                constructor_options["_reporting_policy"] = policy
            if plan.execution.materialization is not None:
                from tributo.inference.materialization import PreparedInferenceWorkers

                prepared_workers = PreparedInferenceWorkers()
                prepared_workers.prepare(
                    opened.dataset,
                    plan,
                    kernel_factory,
                    constructor_options,
                    source_read_cpus=source_read_cpus,
                )
                logger.info(
                    "Inference input prepared: rows=%s bytes=%s",
                    prepared_workers.rows,
                    prepared_workers.size_bytes,
                )
                if self._on_input_prepared is not None:
                    self._on_input_prepared(
                        prepared_workers.rows, prepared_workers.size_bytes
                    )
                predicted = prepared_workers.predictions()
            else:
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
            phase = "sink"
            receipt = sink.write(
                predicted,
                run_id=plan.run_id,
                plan_digest=plan.plan_digest,
            )
        except BaseException as exc:
            _cancel_safely(opened)
            if not isinstance(exc, Exception):
                raise
            if phase == "sink" and isinstance(exc, ResultMaterializationError):
                phase = "materialization"
            return _failed_result(
                plan,
                phase=phase,
                exc=exc,
                ingestion_receipt=opened.receipt,
            )
        finally:
            cleanup_failures = (
                prepared_workers.close() if prepared_workers is not None else 0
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
            input_rows=prepared_workers.rows if prepared_workers is not None else None,
            metrics=(
                {
                    "prepared_input_bytes": prepared_workers.size_bytes,
                    "input_cleanup_failures": cleanup_failures,
                }
                if prepared_workers is not None
                else {}
            ),
            output_rows=receipt.rows_written,
            status="succeeded",
        )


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
            error_type=getattr(exc, "source_error_type", type(exc).__name__),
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


def _source_read_cpus(selection: ResolvedInputSelection) -> float:
    """Reserve at least one CPU, including the known Doris read task override."""
    if selection.descriptor.binding_id != "ray_doris.ray.doris":
        return 1.0
    source = selection.request.source
    if isinstance(source, SqlSourceConfig):
        options = source.ray_remote_args
    elif isinstance(source, ProviderSourceConfig):
        raw_options = source.options.get("ray_remote_args")
        options = (
            RayReadTaskOptions.model_validate(raw_options)
            if raw_options is not None
            else None
        )
    else:
        return 1.0
    if options is None or options.num_cpus is None:
        return 1.0
    return max(1.0, options.num_cpus)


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
        execution=plan.execution,
        run_id=plan.run_id,
        attempt_id=plan.attempt_id,
        submission_id=plan.submission_id,
        parent_run_id=plan.parent_run_id,
    )


__all__ = ["RayMapBatchesExecutor", "prepared_inference_plan"]
