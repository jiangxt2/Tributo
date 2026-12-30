"""Bounded Dispatcher façade and Run Coordinator."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from tributo._common.cpu_io import cpu_io_scope
from tributo._common.immutable import deep_thaw
from tributo._common.reporting.session import reporting_operation
from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmExecutionError,
    AlgorithmExecutionResult,
    AlgorithmRunResult,
    ArtifactDraft,
    DistributionStrategy,
    ExecutionReceipt,
    ExecutionRequest,
    ResolvedAlgorithmPlan,
    StateCoordinationEvidence,
    TorchExecutionEvidence,
    WorkerExecutionEvidence,
    WorkerExecutionResult,
    WorkerResources,
)
from tributo.algorithms.api.errors import EmptyTrainingInputError
from tributo.algorithms.core.contracts import validate_contract_value
from tributo.algorithms.core.planner import AlgorithmPlanner
from tributo.algorithms.core.runtime import RayRuntimeManager
from tributo.algorithms.spi import (
    InputExecutionContext,
    InputResolutionContext,
    InputResolverPort,
    InputRuntimeAdapter,
    PortableRuntimeAdapter,
    ResolvedInputLease,
    RuntimeExecutionEnvelope,
    RuntimeInputBinding,
    WorkerInputPayload,
    WorkerInputPayloadSet,
)
from tributo.exceptions import TributoError
from tributo.training.features.ray_execution import (
    is_ray_preprocessing,
    load_ray_checkpoint_state,
    model_execution_plan,
    prepare_ray_roles,
)
from tributo.training.features.ray_preprocessing import RayPreprocessingSpec
from tributo.util.annotations import DeveloperAPI

logger = logging.getLogger(__name__)


@DeveloperAPI
class AlgorithmRunCoordinator:
    """Own Driver input/runtime resources around one already-resolved plan."""

    def __init__(
        self,
        *,
        resolvers: Mapping[str, InputResolverPort],
        input_adapters: Mapping[str, InputRuntimeAdapter],
        runtimes: Mapping[str, PortableRuntimeAdapter],
    ) -> None:
        self._resolvers = dict(resolvers)
        self._input_adapters = dict(input_adapters)
        self._runtimes = dict(runtimes)

    @reporting_operation
    def execute(
        self,
        plan: ResolvedAlgorithmPlan,
        context: InputExecutionContext,
        artifacts: tuple[ArtifactDraft, ...] = (),
        cancelled: bool = False,
        run_id: str | None = None,
    ) -> AlgorithmRunResult:
        """Open input, invoke the selected Runtime, and close in reverse order."""
        plan.validate_integrity()
        native = is_ray_preprocessing(plan)
        if (
            plan.preprocessing is not None
            and not native
            and (
                plan.distribution_spec is None
                or plan.distribution_spec.strategy
                is not DistributionStrategy.RAY_TRAIN_TORCH
            )
        ):
            raise AlgorithmConfigurationError(
                "fitted preprocessing is not yet connected to this algorithm runtime"
            )
        run_id = run_id or uuid.uuid4().hex
        try:
            runtime = self._runtimes[plan.runtime.runtime_id]
        except KeyError as exc:
            raise AlgorithmConfigurationError(
                f"missing execution component for {exc.args[0]!r}"
            ) from exc
        if (
            plan.preprocessing is not None
            and not native
            and not getattr(runtime, "supports_fitted_preprocessing", False)
        ):
            raise AlgorithmConfigurationError(
                "selected runtime does not support fitted preprocessing"
            )

        leases: list[tuple[str, ResolvedInputLease]] = []
        role_bindings: list[RuntimeInputBinding] = []
        runtime_binding: RuntimeInputBinding | None = None
        worker_result = None
        primary_error: BaseException | None = None
        cleanup_errors: list[Exception] = []
        effective_plan = plan
        state = None
        deferred_preprocessing: object | None = None
        try:
            input_adapters: list[InputRuntimeAdapter] = []
            for binding, descriptor in zip(
                plan.input_bindings.bindings,
                plan.input_descriptors.descriptors,
                strict=True,
            ):
                try:
                    resolver = self._resolvers[descriptor.resolver_id]
                    input_adapter = self._input_adapters[descriptor.resolver_id]
                except KeyError as exc:
                    raise AlgorithmConfigurationError(
                        f"missing execution component for {exc.args[0]!r}"
                    ) from exc
                lease = resolver.open(binding, descriptor, context)
                lease.attach_binding(binding)
                leases.append((binding.name, lease))
                input_adapters.append(input_adapter)
                if not native:
                    role_bindings.append(input_adapter.bind(lease, plan))
            if native:
                from tributo.data.contracts.handles import RayDataHandle

                spec = RayPreprocessingSpec.model_validate(
                    deep_thaw(plan.preprocessing)
                )
                policy = (
                    plan.distribution_spec.policy if plan.distribution_spec else None
                )
                if getattr(policy, "cross_fitted_preprocessing", False):
                    deferred_preprocessing = (
                        context.values.get(spec.reference) if spec.reference else None
                    )
                    model_leases = [lease for _, lease in leases]
                else:
                    raw = plan.primary_input_binding
                    datasets = {}
                    for role, lease in leases:
                        if not isinstance(lease.handle, RayDataHandle):
                            raise AlgorithmConfigurationError(
                                "Ray preprocessing requires Ray Dataset inputs"
                            )
                        datasets[role] = lease.handle.dataset
                    transformed, state = prepare_ray_roles(
                        datasets,
                        spec,
                        raw_columns=raw.feature_names,
                        label=raw.label_name,
                        invocation=context.values,
                        replay=(
                            load_ray_checkpoint_state(plan)
                            if plan.runtime.resume_from is not None
                            and plan.distribution_spec is not None
                            and plan.distribution_spec.strategy
                            in {
                                DistributionStrategy.RAY_ITERATIVE_OPTIMIZATION,
                                DistributionStrategy.RAY_PARALLEL_ENSEMBLE,
                            }
                            else None
                        ),
                    )
                    effective_plan = model_execution_plan(plan, state)
                    model_leases = [
                        ResolvedInputLease(
                            handle=RayDataHandle(transformed[role]),
                            provenance=lease.provenance,
                            binding=effective_plan.input_bindings.get(role),
                        )
                        for role, lease in leases
                    ]
                for input_adapter, model_lease in zip(
                    input_adapters, model_leases, strict=True
                ):
                    role_bindings.append(
                        input_adapter.bind(model_lease, effective_plan)
                    )
            runtime_binding = self._combine_role_bindings(effective_plan, role_bindings)
            base_envelope = RuntimeExecutionEnvelope(
                run_id=run_id,
                plan=effective_plan,
                input_payloads=runtime_binding.payloads,
                artifacts=artifacts,
                cancelled=cancelled,
                preprocessing_input=deferred_preprocessing,
                fitted_preprocessing=state,
            )
            runtime_result = cast(Any, runtime).execute(base_envelope)
            if not isinstance(runtime_result, WorkerExecutionResult) or not isinstance(
                runtime_result.execution, AlgorithmExecutionResult
            ):
                raise AlgorithmExecutionError(
                    "runtime returned an invalid WorkerExecutionResult"
                )
            worker_result = runtime_result
            if (
                plan.contract_bindings is not None
                and runtime_result.execution.status == "succeeded"
            ):
                validate_contract_value(
                    plan.contract_bindings.output,
                    {
                        "status": runtime_result.execution.status,
                        "metrics": deep_thaw(runtime_result.execution.metrics),
                        "outputs": deep_thaw(runtime_result.execution.outputs),
                        "artifacts": [
                            {
                                "name": artifact.name,
                                "kind": artifact.kind,
                                "format": artifact.format,
                                "sha256": artifact.sha256,
                                "trusted": artifact.trusted,
                            }
                            for artifact in runtime_result.execution.artifacts
                        ],
                    },
                )
        except BaseException as exc:
            primary_error = exc
        finally:
            if runtime_binding is not None:
                try:
                    runtime_binding.close()
                except Exception as exc:
                    cleanup_errors.append(exc)
            for role_binding in reversed(role_bindings):
                try:
                    role_binding.close()
                except Exception as exc:
                    cleanup_errors.append(exc)
            worker_failed = (
                worker_result is not None and worker_result.execution.status == "failed"
            )
            for _, lease in reversed(leases):
                try:
                    if primary_error is not None or worker_failed or cancelled:
                        lease.cancel()
                    else:
                        lease.close()
                except Exception as exc:
                    cleanup_errors.append(exc)
        if primary_error is not None:
            if isinstance(primary_error, EmptyTrainingInputError):
                for role, lease in leases:
                    if role != "train":
                        continue
                    receipt = lease.provenance.get("receipt")
                    decisions = (
                        receipt.get("transform_decisions", ())
                        if isinstance(receipt, Mapping)
                        else ()
                    )
                    if isinstance(decisions, (tuple, list)) and any(
                        isinstance(decision, Mapping)
                        and isinstance(
                            transform_type := decision.get("transform_type"), str
                        )
                        and transform_type.startswith("filter_")
                        and decision.get("compiled_result")
                        in ("pushed", "pushed_and_residual")
                        for decision in decisions
                    ):
                        primary_error.args = (f"{primary_error} after source filters",)
                    break
            for cleanup_error in cleanup_errors:
                primary_error.add_note(
                    f"cleanup also failed: {type(cleanup_error).__name__}"
                )
            raise primary_error.with_traceback(primary_error.__traceback__)
        if worker_result is None:
            raise AlgorithmExecutionError(
                "runtime returned without a WorkerExecutionResult"
            )
        if cleanup_errors:
            if worker_result.execution.status == "failed":
                for cleanup_error in cleanup_errors:
                    logger.error(
                        "cleanup failed after algorithm execution failure: %s: %s",
                        type(cleanup_error).__name__,
                        "message redacted",
                    )
            else:
                first_error = cleanup_errors[0]
                raise AlgorithmExecutionError(
                    f"algorithm execution cleanup failed: {type(first_error).__name__}"
                ) from first_error

        try:
            execution_receipt = self._execution_receipt(
                run_id,
                plan,
                worker_result,
            )
            if (
                plan.contract_bindings is not None
                and plan.contract_bindings.coverage is not None
                and execution_receipt is not None
            ):
                validate_contract_value(
                    plan.contract_bindings.coverage,
                    execution_receipt.to_dict(),
                )
        except TributoError as exc:
            if worker_result.execution.status != "failed":
                raise
            logger.warning(
                "Execution evidence unavailable after algorithm failure: %s",
                type(exc).__name__,
            )
            execution_receipt = None
        provenance: Mapping[str, object]
        if len(leases) == 1:
            provenance = leases[0][1].provenance
        else:
            provenance = {role: lease.provenance for role, lease in leases}
        return AlgorithmRunResult(
            run_id=run_id,
            plan_id=plan.plan_id,
            execution=worker_result.execution,
            actual_versions=worker_result.actual_versions,
            input_provenance=provenance,
            worker_metadata=worker_result.worker_metadata,
            execution_receipt=execution_receipt,
        )

    def torch_preflight(
        self,
        plan: ResolvedAlgorithmPlan,
        *,
        run_id: str,
    ) -> None:
        """Run the Torch-only environment check before any input or Ray lease."""
        if (
            plan.distribution_spec is None
            or plan.distribution_spec.strategy
            is not DistributionStrategy.RAY_TRAIN_TORCH
        ):
            raise AlgorithmConfigurationError(
                "Torch preflight requires RAY_TRAIN_TORCH"
            )
        try:
            runtime = self._runtimes[plan.runtime.runtime_id]
        except KeyError as exc:
            raise AlgorithmConfigurationError(
                f"missing execution component for {exc.args[0]!r}"
            ) from exc
        preflight = getattr(runtime, "preflight", None)
        if not callable(preflight):
            raise AlgorithmConfigurationError("selected Torch runtime has no preflight")
        preflight(plan, run_id)

    @staticmethod
    def _combine_role_bindings(
        plan: ResolvedAlgorithmPlan,
        bindings: list[RuntimeInputBinding],
    ) -> RuntimeInputBinding:
        """Combine role payloads by rank without materializing their values."""
        if not bindings:
            raise AlgorithmConfigurationError(
                "algorithm execution requires at least one input binding"
            )
        if len(bindings) == 1:
            return RuntimeInputBinding(bindings[0].payloads)
        counts = {len(binding.payloads) for binding in bindings}
        if len(counts) != 1:
            raise AlgorithmConfigurationError(
                "input roles produced different Worker partition counts"
            )
        roles = tuple(item.name for item in plan.input_bindings.bindings)
        combined_payloads: list[WorkerInputPayloadSet] = []
        for rank in range(len(bindings[0].payloads)):
            role_payloads = tuple(binding.payloads[rank] for binding in bindings)
            if any(not isinstance(item, WorkerInputPayload) for item in role_payloads):
                raise AlgorithmConfigurationError(
                    "input role adapter returned an already-composed payload"
                )
            combined_payloads.append(
                WorkerInputPayloadSet(
                    payloads=cast(tuple[WorkerInputPayload, ...], role_payloads),
                    primary_role=plan.input_bindings.primary_role,
                )
            )
        combined = tuple(combined_payloads)
        if any(
            tuple(payload.input_name for payload in payload_set.payloads) != roles
            for payload_set in combined
        ):
            raise AlgorithmConfigurationError(
                "combined Worker input payload roles drifted from the plan"
            )
        return RuntimeInputBinding(combined)

    @staticmethod
    def _execution_receipt(
        run_id: str,
        plan: ResolvedAlgorithmPlan,
        result: WorkerExecutionResult,
    ) -> ExecutionReceipt | None:
        """Build formal evidence only when the selected runtime supplies it."""
        if plan.distribution_spec is None or plan.runtime.execution_profile is None:
            return None
        metadata = result.worker_metadata
        workers_value = metadata.get("workers")
        state_value = metadata.get("state")
        if not isinstance(workers_value, (list, tuple)) or not isinstance(
            state_value, Mapping
        ):
            raise AlgorithmExecutionError(
                "formal distributed runtime did not return execution evidence"
            )
        try:
            workers = tuple(
                WorkerExecutionEvidence.from_dict(item)
                for item in workers_value
                if isinstance(item, Mapping)
            )
            if len(workers) != len(workers_value):
                raise AlgorithmConfigurationError(
                    "worker evidence entries must be mappings"
                )
            state = StateCoordinationEvidence.from_dict(state_value)
            torch_evidence = None
            if plan.distribution_spec.strategy is DistributionStrategy.RAY_TRAIN_TORCH:
                raw_torch_evidence = metadata.get("torch_evidence")
                if not isinstance(raw_torch_evidence, Mapping):
                    raise AlgorithmConfigurationError(
                        "Torch runtime did not return TorchExecutionEvidence"
                    )
                torch_evidence = TorchExecutionEvidence.from_dict(raw_torch_evidence)
                if torch_evidence.identity.run_id != run_id:
                    raise AlgorithmConfigurationError(
                        "Torch execution evidence run identity does not match invocation"
                    )
                policy = cast(Any, plan.distribution_spec.policy)
                if (
                    not hasattr(policy, "digest")
                    or torch_evidence.policy_digest != policy.digest
                ):
                    raise AlgorithmConfigurationError(
                        "Torch execution evidence policy digest does not match plan"
                    )
                if (
                    torch_evidence.identity.execution_plan_digest
                    != policy.execution_plan.digest
                ):
                    raise AlgorithmConfigurationError(
                        "Torch execution evidence execution plan digest does not match plan"
                    )
                if (
                    torch_evidence.state_layout != policy.state_layout
                    or torch_evidence.parallelism_id != policy.parallelism_id
                ):
                    raise AlgorithmConfigurationError(
                        "Torch execution evidence state layout/topology does not match policy"
                    )
                if torch_evidence.replicated_state is not None and (
                    state_value.get("global_model_digest")
                    != torch_evidence.replicated_state.global_model_digest
                ):
                    raise AlgorithmConfigurationError(
                        "Torch state and evidence global model digests differ"
                    )
                if torch_evidence.stages and torch_evidence.final_stage_id is not None:
                    final_state = next(
                        stage.state_digest
                        for stage in torch_evidence.stages
                        if stage.stage_id == torch_evidence.final_stage_id
                    )
                    if state_value.get("global_model_digest") != final_state:
                        raise AlgorithmConfigurationError(
                            "Torch component state digest does not match final Stage"
                        )
                expected_stages = tuple(
                    stage.stage_id for stage in policy.execution_plan.stages
                )
                observed_stages = tuple(
                    stage.stage_id for stage in torch_evidence.stages
                )
                if torch_evidence.state_layout == "component":
                    if observed_stages != expected_stages:
                        raise AlgorithmConfigurationError(
                            "Torch execution evidence Stage set/order does not match plan"
                        )
                    if (
                        torch_evidence.final_stage_id
                        != policy.execution_plan.final_stage_id
                    ):
                        raise AlgorithmConfigurationError(
                            "Torch execution evidence final Stage does not match plan"
                        )
                final_stage = next(
                    stage
                    for stage in policy.execution_plan.stages
                    if stage.stage_id == policy.execution_plan.final_stage_id
                )
                if {role.role for role in torch_evidence.roles} != set(
                    final_stage.input_roles
                ):
                    raise AlgorithmConfigurationError(
                        "Torch execution evidence roles do not match final Stage"
                    )
                if policy.global_loss_reducer_ref is None:
                    if any(
                        value is not None
                        for value in (
                            torch_evidence.reducer_id,
                            torch_evidence.reducer_api_version,
                            torch_evidence.reducer_schema_id,
                            torch_evidence.reducer_code_digest,
                        )
                    ):
                        raise AlgorithmConfigurationError(
                            "Torch execution evidence declares an unexpected reducer"
                        )
                elif (
                    torch_evidence.reducer_id is None
                    or torch_evidence.reducer_api_version
                    != policy.global_loss_reducer_api_version
                    or torch_evidence.reducer_schema_id
                    != policy.composite_loss_schema_id
                    or torch_evidence.reducer_code_digest
                    != policy.global_loss_reducer_code_digest
                ):
                    raise AlgorithmConfigurationError(
                        "Torch execution evidence reducer does not match policy"
                    )
            input_complete = metadata.get("input_complete")
            driver_rows = metadata.get("driver_materialized_training_rows")
            if not isinstance(input_complete, bool):
                raise AlgorithmConfigurationError(
                    "input_complete evidence must be a boolean"
                )
            if not isinstance(driver_rows, int) or isinstance(driver_rows, bool):
                raise AlgorithmConfigurationError(
                    "driver materialization evidence must be an integer"
                )
        except (AlgorithmConfigurationError, KeyError, TypeError, ValueError) as exc:
            raise AlgorithmExecutionError(
                "formal distributed runtime returned malformed execution evidence"
            ) from exc
        artifact_ids = [artifact.sha256 for artifact in result.execution.artifacts]
        for output_name in ("bundle_id", "manifest_sha256"):
            output_value = result.execution.outputs.get(output_name)
            if isinstance(output_value, str) and output_value not in artifact_ids:
                artifact_ids.append(output_value)
        return ExecutionReceipt(
            run_id=run_id,
            plan_id=plan.plan_id,
            requested_algorithm=plan.resolution.requested_algorithm,
            canonical_algorithm=plan.resolution.algorithm,
            profile=plan.runtime.execution_profile,
            strategy=plan.distribution_spec.strategy,
            requested_worker_count=plan.runtime.worker_count,
            distributed_min_workers=plan.distribution_spec.distributed_min_workers,
            requested_resources_per_worker=WorkerResources(
                num_cpus=plan.runtime.num_cpus,
                num_gpus=plan.runtime.num_gpus,
                memory_bytes=getattr(plan.runtime, "memory_bytes", None),
                custom=plan.runtime.custom_resources,
            ),
            workers=workers,
            input_complete=input_complete,
            state=state,
            result_policy=plan.distribution_spec.result_policy,
            driver_materialized_training_rows=driver_rows,
            artifact_ids=tuple(artifact_ids),
            cluster_resources={},
            torch_evidence=torch_evidence,
        )


@DeveloperAPI
class AlgorithmDispatcher:
    """Public bounded façade that delegates planning and execution."""

    def __init__(
        self,
        planner: AlgorithmPlanner,
        coordinator: AlgorithmRunCoordinator,
        runtime_manager: RayRuntimeManager | None = None,
    ) -> None:
        self._planner = planner
        self._coordinator = coordinator
        self._runtime_manager = runtime_manager or RayRuntimeManager()

    def plan(
        self,
        request: ExecutionRequest,
        context: InputResolutionContext | None = None,
        fit_only: bool = False,
    ) -> ResolvedAlgorithmPlan:
        """Resolve a request without loading code or opening runtime input."""
        if (
            isinstance(request, ExecutionRequest)
            and request.tuning is not None
            and request.tuning.enabled
        ):
            raise AlgorithmConfigurationError("enabled tuning requires execute()")
        return self._planner.plan(request, context, fit_only)

    def explain(
        self,
        request: ExecutionRequest,
        context: InputResolutionContext | None = None,
    ) -> dict[str, object]:
        """Return a credential-free deterministic plan projection."""
        if (
            isinstance(request, ExecutionRequest)
            and request.tuning is not None
            and request.tuning.enabled
        ):
            raise AlgorithmConfigurationError("enabled tuning requires execute()")
        return self._planner.explain(request, context)

    @reporting_operation
    def execute(
        self,
        request: ExecutionRequest,
        context: InputExecutionContext,
        *,
        artifacts: tuple[ArtifactDraft, ...] = (),
        resolution_context: InputResolutionContext | None = None,
        cancelled: bool = False,
    ) -> AlgorithmRunResult:
        """Plan and execute one bounded request."""
        if (
            isinstance(request, ExecutionRequest)
            and request.tuning is not None
            and request.tuning.enabled
        ):
            from tributo.training.training_tuning import tune_training_request

            if cancelled:
                raise AlgorithmExecutionError("training was cancelled before tuning")
            base = replace(
                request,
                tuning=None,
                ray_options={
                    k: v for k, v in request.ray_options.items() if k != "tune"
                },
            )
            base_plan = self.plan(base, resolution_context)
            with tune_training_request(
                request, base_plan, context, resolution_context, self._runtime_manager
            ) as (selected, summary):
                result = self.execute_plan(
                    self.plan(selected, resolution_context),
                    context,
                    artifacts=artifacts,
                )
                return replace(result, tuning=summary)
        if request.ray_options.get("tune"):
            raise AlgorithmConfigurationError("ray_options.tune requires tuning")
        plan = self.plan(request, resolution_context)
        return self.execute_plan(
            plan,
            context,
            artifacts=artifacts,
            cancelled=cancelled,
        )

    @reporting_operation
    def execute_plan(
        self,
        plan: ResolvedAlgorithmPlan,
        context: InputExecutionContext,
        *,
        artifacts: tuple[ArtifactDraft, ...] = (),
        cancelled: bool = False,
    ) -> AlgorithmRunResult:
        """Execute one already validated plan through the normal lifecycle."""
        plan.validate_integrity()
        if plan.runtime.execution_profile is None or plan.distribution_spec is None:
            raise AlgorithmConfigurationError(
                "execution requires a portable DistributionSpec and profile"
            )
        if (
            plan.preprocessing is not None
            and not is_ray_preprocessing(plan)
            and plan.distribution_spec.strategy
            is not DistributionStrategy.RAY_TRAIN_TORCH
        ):
            raise AlgorithmConfigurationError(
                "fitted preprocessing is not yet connected to this algorithm runtime"
            )
        is_torch = (
            plan.distribution_spec.strategy is DistributionStrategy.RAY_TRAIN_TORCH
        )
        if is_torch and cancelled:
            raise AlgorithmExecutionError("Torch execution was cancelled")
        run_id = uuid.uuid4().hex if is_torch else None
        if is_torch and plan.preprocessing is None:
            torch_run_id = cast(str, run_id)
            self._coordinator.torch_preflight(plan, run_id=torch_run_id)
        resources = WorkerResources(
            num_cpus=plan.runtime.num_cpus,
            num_gpus=plan.runtime.num_gpus,
            memory_bytes=getattr(plan.runtime, "memory_bytes", None),
            custom=plan.runtime.custom_resources,
        )
        with (
            self._runtime_manager.open(
                plan.runtime.execution_profile,
                resources_per_worker=resources,
                worker_count=plan.runtime.worker_count,
                **(
                    {"init_options": plan.ray_options["init"]}
                    if plan.ray_options.get("init")
                    else {}
                ),
            ) as runtime_session,
            cpu_io_scope(plan.runtime.cpu_io),
        ):
            result = self._coordinator.execute(
                plan,
                context,
                artifacts,
                cancelled=cancelled,
                run_id=run_id,
            )
            receipt = result.execution_receipt
            if receipt is None:
                return result
            updated_receipt = replace(
                cast(ExecutionReceipt, receipt),
                cluster_resources=dict(runtime_session.cluster_resources),
                runtime_owned=runtime_session.runtime_owned,
                resource_preflight=runtime_session.resource_preflight,
            )
            return replace(result, execution_receipt=updated_receipt)


__all__ = ["AlgorithmDispatcher", "AlgorithmRunCoordinator"]
