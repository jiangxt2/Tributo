"""Execute a platform attempt through the shared SDK and publish its receipt."""

import os
from importlib.metadata import version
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
    DatasetInput,
    Deployment,
    MappingInput,
    PlatformError,
    PlatformModel,
    RuntimeProfile,
    SourceRevision,
    read_deployment,
    worker_source,
)

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Algorithm = Literal["xgboost", "x_learner"]
TrainingRole = Literal["train", "validation"]
REQUEST_ENV = "TRIBUTO_PLATFORM_TRAINING_REQUEST"
LOG_PREFIX = "Tributo training: "
LOG_EVENTS = ("Executing SDK training.", "Publishing execution result.")
RECEIPT_PREFIX = "TRIBUTO_PLATFORM_TRAINING_RESULT "


class TrainingInput(PlatformModel):
    dataset: DatasetInput
    source: SourceRevision
    mapping: MappingInput


class TrainingExecution(PlatformModel):
    version: Literal[1] = 1
    project: str
    run_id: UUID
    attempt_id: UUID
    submission_id: str
    request_digest: Digest
    cluster_id: str
    profile: RuntimeProfile
    algorithm: Algorithm
    config: dict[str, Any]
    inputs: dict[TrainingRole, TrainingInput] = Field(default_factory=dict)
    sdk_inputs: dict[TrainingRole, AlgorithmInputConfig] | None = None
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


def _train(execution: TrainingExecution, deployment: Deployment) -> dict[str, Any]:
    from tributo._common.immutable import deep_thaw
    from tributo.algorithms.composition import build_algorithm_dispatcher
    from tributo.data.ingestion import IngestionRequest
    from tributo.integrations.algorithm_inputs.execution_config import (
        algorithm_execution_inputs,
    )

    inputs = dict(execution.sdk_inputs or {})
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
    request, inputs_context, resolution = algorithm_execution_inputs(
        execution.sdk_config(inputs)
    )
    print(LOG_PREFIX + LOG_EVENTS[0], flush=True)
    result = build_algorithm_dispatcher().execute(
        request, inputs_context, resolution_context=resolution
    )
    if result.execution.status != "succeeded" or result.execution_receipt is None:
        raise PlatformError(
            "Training did not produce a complete SDK execution receipt."
        )
    outputs = result.execution.outputs
    ref = BundleRef(
        canonical_uri=str(outputs["bundle_uri"]),
        bundle_id=str(outputs["bundle_id"]),
        manifest_sha256=str(outputs["manifest_sha256"]),
    )
    return {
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
    sdk_version = version("tributo")
    status: Literal["succeeded", "failed"] = "succeeded"
    try:
        outcome = _train(execution, deployment)
    except Exception as error:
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
    print(LOG_PREFIX + LOG_EVENTS[1], flush=True)
    print(RECEIPT_PREFIX + receipt.model_dump_json(), flush=True)
    return 0 if status == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
