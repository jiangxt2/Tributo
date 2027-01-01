"""Ray Joblib Runtime for estimators with internal independent fit tasks."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import ray

from tributo._common.ray_options import task_options
from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmExecutionError,
    AlgorithmExecutionResult,
    AlgorithmInputError,
    DistributionStrategy,
    JoblibEstimatorPolicy,
    ResolvedAlgorithmPlan,
    ResultPolicy,
    WorkerExecutionEvidence,
    WorkerExecutionResult,
    WorkerResources,
)
from tributo.algorithms.api.errors import ContextLimitError, EstimatorInputError
from tributo.algorithms.api.models import FORMAL_DISTRIBUTED_STRATEGY_CONTRACTS
from tributo.algorithms.spi import (
    FittedModelEvaluator,
    JoblibEstimatorRecipe,
    MaterializedTabularInputView,
    RuntimeExecutionEnvelope,
)
from tributo.integrations.algorithm_runtimes.decomposition import (
    actual_versions,
    assigned_resources,
    codec_payload,
    execution_result,
    fitted_model_metrics,
    load_algorithm,
    prepare_input,
    runtime_identity,
)
from tributo.training.features.ray_preprocessing import RayFittedPreprocessing
from tributo.util.annotations import DeveloperAPI

RAY_JOBLIB_ESTIMATOR_RUNTIME_ID = FORMAL_DISTRIBUTED_STRATEGY_CONTRACTS[
    DistributionStrategy.RAY_JOBLIB_ESTIMATOR
].runtime_id
_MAX_MODEL_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class _JoblibFitResult:
    execution: AlgorithmExecutionResult
    actual_versions: Mapping[str, str]
    model_digest: str
    row_count: int
    task_id: str
    job_id: str
    fit_operations: tuple[str, ...]
    single_worker: WorkerExecutionEvidence | None


def _worker_options(plan: ResolvedAlgorithmPlan) -> dict[str, Any]:
    return task_options(
        plan,
        "fit",
        num_cpus=plan.runtime.num_cpus,
        num_gpus=plan.runtime.num_gpus,
        memory=plan.runtime.memory_bytes,
        resources=dict(plan.runtime.custom_resources),
        scheduling_strategy="SPREAD",
    )


def _policy(plan: ResolvedAlgorithmPlan) -> JoblibEstimatorPolicy:
    plan.validate_integrity()
    spec = plan.distribution_spec
    if (
        spec is None
        or spec.strategy is not DistributionStrategy.RAY_JOBLIB_ESTIMATOR
        or not isinstance(spec.policy, JoblibEstimatorPolicy)
    ):
        raise AlgorithmConfigurationError(
            "RayJoblibEstimatorRuntime requires a ray_joblib_estimator policy"
        )
    return spec.policy


def _row_count(inputs: Mapping[str, object], primary_role: str) -> int:
    try:
        view = inputs[primary_role]
    except KeyError as exc:
        raise AlgorithmInputError(
            "Joblib estimator input is missing its primary role"
        ) from exc
    if not isinstance(view, MaterializedTabularInputView):
        raise AlgorithmInputError(
            "Joblib estimator requires a materialized tabular primary input"
        )
    if view.row_count < 1:
        raise AlgorithmInputError("Joblib estimator input must not be empty")
    return view.row_count


def _validate_parallelism_contract(
    recipe: JoblibEstimatorRecipe,
    policy: JoblibEstimatorPolicy,
) -> tuple[str, ...]:
    contract = recipe.parallelism_contract()
    if not isinstance(contract, Mapping):
        raise AlgorithmConfigurationError(
            "Joblib parallelism_contract must return a mapping"
        )
    operations = contract.get("fit_operations")
    if not isinstance(operations, (tuple, list)) or any(
        not isinstance(item, str) or not item for item in operations
    ):
        raise AlgorithmConfigurationError(
            "Joblib parallelism contract requires fit_operations"
        )
    normalized = tuple(operations)
    if normalized != policy.fit_operations:
        raise AlgorithmConfigurationError(
            "Joblib recipe fit_operations conflict with DistributionSpec"
        )
    exactness = contract.get("exactness")
    if exactness != policy.exactness.value:
        raise AlgorithmConfigurationError(
            "Joblib recipe exactness conflicts with DistributionSpec"
        )
    return normalized


def _fit_prepared_estimator(
    plan: ResolvedAlgorithmPlan,
    recipe: JoblibEstimatorRecipe,
    fit: Callable[..., object],
    arguments: tuple[tuple[object, ...], dict[str, object]],
    run_id: str,
    rows: int,
    operations: tuple[str, ...],
    versions: Mapping[str, str] | None = None,
    inputs: Mapping[str, object] | None = None,
    fitted_preprocessing: RayFittedPreprocessing | None = None,
) -> _JoblibFitResult:
    """Fit, bound the model and finish the result in the same process."""
    single_worker = plan.runtime.worker_count == 1
    if single_worker:
        versions = actual_versions(plan)

    from joblib import parallel_backend
    from ray.util.joblib import register_ray

    if not single_worker:
        register_ray()
    try:
        backend = (
            nullcontext()
            if single_worker
            else parallel_backend(
                "ray",
                n_jobs=plan.runtime.worker_count,
                ray_remote_args=_worker_options(plan),
            )
        )
        with backend:
            fitted = fit(*arguments[0], **arguments[1])
    except Exception as exc:
        raise AlgorithmExecutionError(
            f"Joblib estimator fit failed: {type(exc).__name__}"
        ) from exc

    model = recipe.extract_model(fitted)
    _, model_digest = codec_payload(
        recipe.model_codec(), model, max_bytes=_MAX_MODEL_BYTES
    )
    identity = runtime_identity()
    worker = None
    if single_worker:
        task_id = identity["task_id"]
        worker_id = identity["worker_id"]
        worker = WorkerExecutionEvidence(
            worker_id=worker_id,
            node_id=identity["node_id"],
            rank=0,
            world_size=1,
            shard_id=hashlib.sha256(
                f"joblib:{task_id}:{worker_id}".encode("utf-8")
            ).hexdigest(),
            resources=assigned_resources(),
            rows_processed=rows,
            input_rows={plan.input_bindings.primary_role: rows},
        )
    return _JoblibFitResult(
        execution=execution_result(
            model=model,
            plan=plan,
            run_id=run_id,
            fitted_preprocessing=fitted_preprocessing,
            metrics={
                "row_count": rows,
                **fitted_model_metrics(plan, recipe, model, inputs or {}),
            },
        ),
        actual_versions=versions if versions is not None else actual_versions(plan),
        model_digest=model_digest,
        row_count=rows,
        task_id=identity["task_id"],
        job_id=identity["job_id"],
        fit_operations=operations,
        single_worker=worker,
    )


_fit_single_worker = ray.remote(max_retries=0)(_fit_prepared_estimator)


@ray.remote(num_cpus=0, max_retries=0)
def _fit_estimator(envelope: RuntimeExecutionEnvelope) -> _JoblibFitResult:
    plan = envelope.plan
    versions = (
        actual_versions(plan) if plan.environment.dependency_alternatives else None
    )
    policy = _policy(plan)
    recipe = load_algorithm(plan, JoblibEstimatorRecipe, envelope.artifacts)
    operations = _validate_parallelism_contract(recipe, policy)
    prepared = prepare_input(plan, envelope.input_payloads[0])
    try:
        rows = _row_count(prepared.views, plan.input_bindings.primary_role)
        if rows > policy.max_materialized_rows:
            raise EstimatorInputError(
                "Joblib estimator input exceeds max_materialized_rows: "
                f"observed={rows}, limit={policy.max_materialized_rows}"
            )
        estimator = recipe.build_estimator(plan.algorithm_config)
        fit = getattr(estimator, "fit", None)
        set_params = getattr(estimator, "set_params", None)
        if not callable(fit) or not callable(set_params):
            raise AlgorithmConfigurationError(
                "Joblib recipe must build an estimator with fit() and set_params()"
            )
        try:
            set_params(**{policy.n_jobs_parameter: plan.runtime.worker_count})
        except Exception as exc:
            raise AlgorithmConfigurationError(
                "Joblib estimator rejected the declared n_jobs parameter"
            ) from exc
        arguments = recipe.fit_arguments(prepared.views, plan.algorithm_config)
        if (
            not isinstance(arguments, tuple)
            or len(arguments) != 2
            or not isinstance(arguments[0], tuple)
            or not isinstance(arguments[1], Mapping)
        ):
            raise AlgorithmConfigurationError(
                "Joblib fit_arguments must return (tuple, mapping)"
            )
        fit_arguments = (arguments[0], dict(arguments[1]))
        evaluation_inputs = (
            prepared.views
            if plan.distribution_spec is not None
            and plan.distribution_spec.result_policy is ResultPolicy.FIT_ONLY
            and isinstance(recipe, FittedModelEvaluator)
            else None
        )
        if plan.runtime.worker_count == 1:
            # Ray Data must finish reading before the fit holds its CPUs.
            result: _JoblibFitResult = ray.get(
                _fit_single_worker.options(**_worker_options(plan)).remote(
                    plan,
                    recipe,
                    fit,
                    fit_arguments,
                    envelope.run_id,
                    rows,
                    operations,
                    inputs=evaluation_inputs,
                    fitted_preprocessing=envelope.fitted_preprocessing,
                )
            )
            return result
        return _fit_prepared_estimator(
            plan,
            recipe,
            fit,
            fit_arguments,
            envelope.run_id,
            rows,
            operations,
            versions,
            evaluation_inputs,
            envelope.fitted_preprocessing,
        )
    finally:
        prepared.close()


def _joblib_workers(
    plan: ResolvedAlgorithmPlan,
    result: _JoblibFitResult,
) -> tuple[tuple[WorkerExecutionEvidence, ...], int]:
    if result.single_worker is not None:
        return (result.single_worker,), 0

    from ray.util import state

    deadline = time.monotonic() + 10.0
    matching: list[Any] = []
    while time.monotonic() < deadline:
        tasks = state.list_tasks(
            filters=[("job_id", "=", result.job_id)],
            detail=True,
            limit=10_000,
            timeout=5,
            raise_on_missing_output=False,
        )
        matching = [
            task
            for task in tasks
            if task.parent_task_id == result.task_id
            and task.func_or_class_name == "PoolActor.run_batch"
            and isinstance(task.worker_id, str)
            and task.worker_id
            and isinstance(task.node_id, str)
            and task.node_id
            and task.state not in {"FAILED", "NIL"}
        ]
        if len({task.worker_id for task in matching}) >= plan.runtime.worker_count:
            break
        time.sleep(0.1)
    identities: dict[str, str] = {}
    for task in matching:
        identities.setdefault(task.worker_id, task.node_id)
    if len(identities) != plan.runtime.worker_count:
        raise AlgorithmExecutionError(
            "Ray Joblib evidence did not observe the requested distinct Workers: "
            f"requested={plan.runtime.worker_count}, observed={len(identities)}"
        )
    resources = WorkerResources(
        num_cpus=plan.runtime.num_cpus,
        num_gpus=plan.runtime.num_gpus,
        custom=plan.runtime.custom_resources,
    )
    workers = tuple(
        WorkerExecutionEvidence(
            worker_id=worker_id,
            node_id=node_id,
            rank=rank,
            world_size=plan.runtime.worker_count,
            shard_id=hashlib.sha256(
                f"joblib:{result.task_id}:{worker_id}".encode("utf-8")
            ).hexdigest(),
            resources=resources,
            rows_processed=result.row_count,
            input_rows={plan.input_bindings.primary_role: result.row_count},
        )
        for rank, (worker_id, node_id) in enumerate(sorted(identities.items()))
    )
    return workers, len(matching)


@DeveloperAPI
class RayJoblibEstimatorRuntime:
    """Execute estimator-internal Joblib tasks without Driver data materialization."""

    @property
    def runtime_id(self) -> str:
        """Return the formal runtime identity."""
        return RAY_JOBLIB_ESTIMATOR_RUNTIME_ID

    def execute(self, envelope: RuntimeExecutionEnvelope) -> WorkerExecutionResult:
        """Fit one estimator and bind observed Joblib tasks to the final model."""
        if not ray.is_initialized():
            raise AlgorithmExecutionError(
                "Ray must be initialized before Joblib estimator execution"
            )
        if envelope.cancelled:
            raise AlgorithmExecutionError("Joblib estimator execution was cancelled")
        _policy(envelope.plan)
        if len(envelope.input_payloads) != 1:
            raise AlgorithmInputError(
                "Joblib estimator requires one unsplit full-dataset payload"
            )
        try:
            result = ray.get(_fit_estimator.remote(envelope))
            workers, task_count = _joblib_workers(envelope.plan, result)
        except ray.exceptions.RayError as exc:
            cause = getattr(exc, "cause", None)
            if type(cause) is EstimatorInputError:
                raise AlgorithmInputError(str(cause)) from None
            if (
                isinstance(exc, ray.exceptions.RayTaskError)
                and type(cause) is ContextLimitError
            ):
                raise ContextLimitError(*cause.args) from None
            raise AlgorithmExecutionError(
                f"Ray Joblib estimator execution failed: {type(exc).__name__}"
            ) from exc
        policy = _policy(envelope.plan)
        return WorkerExecutionResult(
            execution=result.execution,
            actual_versions=result.actual_versions,
            worker_metadata={
                "topology": "ray_joblib_estimator",
                "workers": [worker.to_dict() for worker in workers],
                "state": {
                    "coordination": "estimator_internal",
                    "synchronized": True,
                    "bounded": True,
                    "global_model_digest": result.model_digest,
                    "details": {
                        "execution_capability": (
                            "single_worker"
                            if result.single_worker is not None
                            else "estimator_internal_parallel"
                        ),
                        "fit_operations": ",".join(result.fit_operations),
                        "exactness": policy.exactness.value,
                        "joblib_task_count": task_count,
                        "observed_worker_count": len(workers),
                    },
                },
                "input_complete": True,
                "driver_materialized_training_rows": 0,
            },
        )


__all__ = ["RayJoblibEstimatorRuntime"]
