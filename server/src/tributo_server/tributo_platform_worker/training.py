"""Execute a platform attempt through the shared SDK and publish its receipt."""

import os
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import Field, StringConstraints

from tributo.config import AlgorithmExecutionConfig, AlgorithmInputConfig
from tributo.data.ingestion import (
    _diagnose_failure,
    _diagnostic_error_type,
    _explicit_failure_chain,
    _FailureDiagnostic,
)
from tributo.exporting.models import BundleRef

from .contracts import (
    AlgorithmName,
    DatasetInput,
    Deployment,
    MappingInput,
    PlatformError,
    PlatformModel,
    RuntimeProfile,
    SourceRevision,
    TrainingRole,
    credentials,
    read_deployment,
    worker_source,
)
from .events import Level, event, trace

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
REQUEST_ENV = "TRIBUTO_PLATFORM_TRAINING_REQUEST"
LOG_PREFIX = "Tributo training: "
LOG_EVENTS = ("Executing SDK training.", "Publishing execution result.")
RECEIPT_PREFIX = "TRIBUTO_PLATFORM_TRAINING_RESULT "


class TrainingInput(PlatformModel):
    dataset: DatasetInput
    source: SourceRevision
    mapping: MappingInput


# One bounded, serial search per example. Only these scalar settings can change.
GRIDS = {
    "xgboost": ("model.max_depth", [2, 3, 4]),
    "lightgbm": ("model.num_leaves", [7, 15, 31]),
    "random_forest": ("n_estimators", [8, 12, 16]),
    "linear_regression": ("learning_rate", [0.01, 0.025, 0.05]),
    "logistic_regression": ("learning_rate", [0.05, 0.1, 0.25]),
    "kmeans": ("seed", [0, 1, 2]),
    "dnn": ("optimizer.learning_rate", [0.0005, 0.001, 0.002]),
    "pu": ("optimizer.learning_rate", [0.0005, 0.001, 0.002]),
    "x_learner": ("training.num_rounds", [2, 4, 6]),
}


class TrainingExecution(PlatformModel):
    example: bool = False
    example_dataset: Literal["Covertype", "Criteo Uplift"] | None = None
    log_level: Level = "INFO"
    tune: bool = False
    version: Literal[1] = 1
    project: str
    run_id: UUID
    attempt_id: UUID
    submission_id: str
    request_digest: Digest
    cluster_id: str
    profile: RuntimeProfile
    algorithm: AlgorithmName
    config: dict[str, Any]
    inputs: dict[TrainingRole, TrainingInput] = Field(default_factory=dict)
    sdk_inputs: dict[TrainingRole, AlgorithmInputConfig] | None = None
    credential_refs: dict[str, str] = Field(default_factory=dict)
    dataset_revisions: dict[str, UUID] = Field(default_factory=dict)
    preprocessing: dict[str, Any] | None = None
    workers: int = Field(gt=0, le=1024)
    cpus_per_worker: float = Field(gt=0, le=1024)

    def sdk_config(
        self, inputs: dict[TrainingRole, AlgorithmInputConfig] | None = None
    ) -> AlgorithmExecutionConfig:
        return AlgorithmExecutionConfig(
            algorithm=self.algorithm,
            profile="cluster",
            worker_count=self.workers,
            resources_per_worker={"num_cpus": self.cpus_per_worker},
            inputs=self.sdk_inputs if inputs is None else inputs,
            algorithm_config=self.config,
            preprocessing=self.preprocessing,
        )


class TrainingReceipt(PlatformModel):
    version: Literal[1] = 1
    run_id: UUID
    attempt_id: UUID
    submission_id: str
    request_digest: Digest
    sdk_version: str
    status: Literal["succeeded", "failed"]
    execution_id: str | None = None
    plan_id: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    execution_receipt: dict[str, Any] | None = None
    tuning: dict[str, Any] | None = None
    bundle: BundleRef | None = None
    diagnostic: str | None = Field(
        default=None, pattern=r"^Training failed \([A-Za-z_][A-Za-z0-9_]*\)\.$"
    )
    failure: _FailureDiagnostic | None = None


def verify_worker_target(execution: TrainingExecution, deployment: Deployment) -> None:
    target = deployment.clusters.get(execution.profile.target)
    if (
        deployment.project != execution.project
        or target is None
        or (target.instance, target.environment)
        != (
            os.environ.get("TRIBUTO_PLATFORM_INSTANCE"),
            os.environ.get("TRIBUTO_PLATFORM_ENVIRONMENT"),
        )
        or (target.instance, target.environment)
        != (execution.profile.instance, execution.profile.environment)
    ):
        raise PlatformError("The training destination is no longer authorized.")


def tuning_plan(config: AlgorithmExecutionConfig):
    from ray import tune

    from tributo.integrations.algorithm_inputs.execution_config import (
        algorithm_execution_inputs,
    )
    from tributo.training.portable_tune import (
        PortableTuneRunner,
        resolve_tune_objective,
    )
    from tributo.training.registry import _registry

    key, values = GRIDS[config.algorithm]
    descriptor = _registry.distributed_descriptor(
        config.algorithm, config.operation, config.implementation_id
    )
    request, context, resolution = algorithm_execution_inputs(config)
    objective = {
        "xgboost": "validation-logloss",
        "dnn": "val_loss",
        "pu": "val_loss",
    }.get(config.algorithm)
    metric, mode = resolve_tune_objective(
        descriptor, request, objective, None, search_paths=[key]
    )
    runner = PortableTuneRunner(
        descriptor,
        request,
        tune.TuneConfig(metric=metric, mode=mode, max_concurrent_trials=1),
        {key: tune.grid_search(values)},
        context,
        resolution,
        report_completion=True,
    )
    return runner, key, metric, mode


def _tune(execution: TrainingExecution, config: AlgorithmExecutionConfig, root: Path):
    import ray
    from ray import tune

    from tributo.exceptions import JobExecutionError
    from tributo.training.config import apply_dot_overrides
    from tributo.training.portable_tune import select_completed_trial

    runner, key, metric, mode = tuning_plan(config)
    if not ray.is_initialized():
        ray.init(address="auto")
    required = 1 + execution.workers * execution.cpus_per_worker
    if ray.cluster_resources().get("CPU", 0) < required:
        raise PlatformError(f"Local tuning needs at least {required:g} CPUs.")

    class Progress(tune.Callback):
        def on_trial_start(self, iteration, trials, trial, **info):
            event("starting_trial", len(trials))

        def on_trial_complete(self, iteration, trials, trial, **info):
            event("trial", sum(t.status == "TERMINATED" for t in trials))

    results = runner.run(
        run_config=tune.RunConfig(
            name=str(execution.attempt_id),
            storage_path=str(root),
            callbacks=[Progress()],
        ),
        trainer_owns_workers=execution.algorithm
        in {"xgboost", "lightgbm", "x_learner"},
    )
    trials = list(results)
    best = select_completed_trial(trials, metric, mode, frozenset([key]))
    best["trials"] = []
    for trial in trials:
        try:
            value = select_completed_trial([trial], metric, mode, frozenset([key]))[
                "objective_value"
            ]
        except JobExecutionError:
            value = None
        best["trials"].append(
            {"parameter": (trial.config or {}).get(key), "score": value}
        )
    updated = apply_dot_overrides(config.algorithm_config, best["parameters"])
    return config.model_copy(update={"algorithm_config": updated}), best


def _train(execution: TrainingExecution, deployment: Deployment) -> dict[str, Any]:
    from tributo._common.immutable import deep_thaw
    from tributo.algorithms.composition import build_algorithm_dispatcher
    from tributo.data.ingestion import IngestionRequest
    from tributo.integrations.algorithm_inputs.execution_config import (
        algorithm_execution_inputs,
    )

    inputs = dict(execution.sdk_inputs or {})
    for role, ref in execution.credential_refs.items():
        auth = credentials(ref)
        item = inputs[role]
        source = item.ingestion.source.model_copy(
            update={"user": auth.username, "password": auth.password.get_secret_value()}
        )
        inputs[role] = item.model_copy(
            update={"ingestion": item.ingestion.model_copy(update={"source": source})}
        )
    for role, bound in execution.inputs.items():
        mapping = bound.mapping
        features = list(mapping.features)
        if execution.algorithm == "x_learner":
            features.extend((mapping.identity, mapping.treatment))
        inputs[role] = AlgorithmInputConfig(
            ingestion=IngestionRequest(
                source=worker_source(deployment, bound.source, bound.dataset),
                engine="tributo.ray_data",
                transforms=bound.dataset.filters,
            ),
            features=features,
            label=mapping.label,
        )
    config = execution.sdk_config(inputs)
    summary = None
    event("inputs", len(inputs))
    if "train" in inputs:
        event("features", len(inputs["train"].features))
    transformations = sum(
        len(item.ingestion.transforms.steps) for item in inputs.values()
    )
    if transformations:
        event("transforms", transformations)
    if execution.preprocessing:
        event("preprocess", len(execution.preprocessing.get("steps", [])))
    if execution.tune:
        event("tune")
        if deployment.prediction_output is None:
            raise PlatformError("The local tuning workspace is unavailable.")
        config, summary = _tune(
            execution, config, deployment.prediction_output.parent / "tuning"
        )
        event("best")
    request, inputs_context, resolution = algorithm_execution_inputs(config)
    event("fit")
    result = build_algorithm_dispatcher().execute(
        request, inputs_context, resolution_context=resolution
    )
    if result.execution.status != "succeeded" or result.execution_receipt is None:
        raise PlatformError(
            "Training did not produce a complete SDK execution receipt."
        )
    event("fit_done")
    metrics = result.execution.metrics
    rows = metrics.get("row_count")
    if isinstance(rows, int) and rows > 0:
        event("training_rows", rows)
    if metrics:
        event("scores", len(metrics))
    event("bundle")
    outputs = result.execution.outputs
    ref = BundleRef(
        canonical_uri=str(outputs["bundle_uri"]),
        bundle_id=str(outputs["bundle_id"]),
        manifest_sha256=str(outputs["manifest_sha256"]),
    )
    return {
        **({"tuning": summary} if summary else {}),
        "execution_id": result.run_id,
        "plan_id": result.plan_id,
        "metrics": deep_thaw(result.execution.metrics),
        "execution_receipt": result.execution_receipt.to_dict(),
        "bundle": ref,
    }


def main() -> int:
    execution = TrainingExecution.model_validate_json(os.environ[REQUEST_ENV])
    deployment = read_deployment(os.environ["TRIBUTO_PLATFORM_CONFIG"])
    verify_worker_target(execution, deployment)
    from tributo._common.logging import configure_logging

    configure_logging(level=execution.log_level)
    event("train")
    event("workers", execution.workers)
    sdk_version = version("tributo")
    status: Literal["succeeded", "failed"] = "succeeded"
    try:
        outcome = _train(execution, deployment)
    except Exception as error:
        trace(error)
        event("failure", level="ERROR")
        status = "failed"
        failure = _diagnose_failure(error, stage="training", category="execution")
        if any(
            isinstance(cause, FileNotFoundError)
            for cause in _explicit_failure_chain(error)
        ):
            failure = failure.model_copy(update={"diagnostic_code": "file_not_found"})
        outcome = {
            "diagnostic": f"Training failed ({_diagnostic_error_type(type(error).__name__)}).",
            "failure": failure,
        }
    receipt = TrainingReceipt(
        run_id=execution.run_id,
        attempt_id=execution.attempt_id,
        submission_id=execution.submission_id,
        request_digest=execution.request_digest,
        sdk_version=sdk_version,
        status=status,
        **outcome,
    )
    event("published")
    print(RECEIPT_PREFIX + receipt.model_dump_json(), flush=True)
    return 0 if status == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
