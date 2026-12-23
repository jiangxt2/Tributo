"""Run a bounded, deployment-controlled read and capability check with Ray Jobs."""

import os
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from typing import Literal

from pydantic import Field

from .contracts import (
    DatasetInput,
    Deployment,
    Name,
    PlatformError,
    PlatformModel,
    SourceRevision,
    SourceTarget,
    credentials,
    read_deployment,
)

_RECEIPT = "TRIBUTO_PLATFORM_PROBE "
_PACKAGES = {"doris": "ray-doris", "clickhouse": "ray-clickhouse"}


class ProbeRequest(PlatformModel):
    project: Name
    instance: Name
    environment: Name
    source: SourceRevision
    dataset: DatasetInput


class ProbeEvidence(PlatformModel):
    observed_at: datetime
    packages: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    worker_cpus: tuple[float, ...] = ()
    read: bool = False
    algorithm_dependency: Literal["verified", "missing_or_incompatible", "unknown"] = (
        "unknown"
    )
    reason: str


def source_target(deployment: Deployment, source: SourceRevision) -> SourceTarget:
    active = deployment.sources.get(source.target)
    if active is None or active != source.target_config:
        raise PlatformError("The pinned source target is no longer authorized.")
    return active


def _xgboost_environment() -> dict[str, str] | None:
    from tributo.algorithms import validate_worker_environment
    from tributo.algorithms.api import AlgorithmDependencyError
    from tributo.algorithms.builtin.xgboost.descriptor import XGBOOST_DESCRIPTOR

    try:
        return validate_worker_environment(XGBOOST_DESCRIPTOR.registration.environment)
    except AlgorithmDependencyError:
        return None


def _worker_algorithm_dependency(
    node_ids: tuple[str, ...],
) -> Literal["verified", "missing_or_incompatible", "unknown"]:
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    expected = _xgboost_environment()
    if expected is None:
        return "missing_or_incompatible"
    if not node_ids:
        return "unknown"

    check = ray.remote(num_cpus=0)(_xgboost_environment)
    checks = [
        check.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=node_id, soft=False
            )
        ).remote()
        for node_id in node_ids
    ]
    try:
        actual = ray.get(checks, timeout=10)
    except ray.exceptions.RayError:
        for check_ref in checks:
            ray.cancel(check_ref)
        return "unknown"
    return (
        "verified"
        if all(versions == expected for versions in actual)
        else "missing_or_incompatible"
    )


def inspect_worker(request: ProbeRequest, deployment: Deployment) -> ProbeEvidence:
    import ray

    from tributo.data.ingestion import (
        IngestionRequest,
        IngestionRuntimeContext,
        ReadOptions,
        _diagnose_failure,
        open_ingestion,
        ray_worker_distribution_probe,
    )
    from tributo.data.source_config import SqlPartitioning, SqlSourceConfig

    now = datetime.now(UTC)
    if deployment.project != request.project or (
        os.environ.get("TRIBUTO_PLATFORM_INSTANCE"),
        os.environ.get("TRIBUTO_PLATFORM_ENVIRONMENT"),
    ) != (request.instance, request.environment):
        return ProbeEvidence(
            observed_at=now,
            reason="Worker environment identity differs from the selected target.",
        )
    target = source_target(deployment, request.source)
    read_identity = credentials(target.worker_ref)
    packages: dict[str, tuple[str, ...]] = {}
    missing = []
    for package in (
        "tributo",
        "ray",
        _PACKAGES[target.dialect],
        "xgboost",
        "xgboost-cpu",
    ):
        try:
            packages.update(ray_worker_distribution_probe((package,)))
        except PackageNotFoundError:
            missing.append(package)
    workers = {
        node["NodeID"]: float(node["Resources"].get("CPU", 0))
        for node in ray.nodes()
        if node.get("Alive") and node["Resources"].get("CPU", 0) > 0
    }
    evidence = ProbeEvidence(
        observed_at=now,
        packages=packages,
        worker_cpus=tuple(workers.values()),
        algorithm_dependency=_worker_algorithm_dependency(tuple(workers)),
        reason="Worker read completed.",
    )
    if any(
        package in missing for package in ("tributo", "ray", _PACKAGES[target.dialect])
    ):
        return evidence.model_copy(
            update={
                "reason": "Target nodes are missing an SDK or connector dependency."
            }
        )
    source = SqlSourceConfig(
        dialect=target.dialect,
        host=target.host,
        port=target.port,
        http_port=target.http_port,
        database=target.database,
        table=request.dataset.table,
        columns=list(request.dataset.columns),
        partitioning=SqlPartitioning(mode="single")
        if target.dialect == "clickhouse"
        else None,
        user=read_identity.username,
        password=read_identity.password.get_secret_value(),
    )
    try:
        with open_ingestion(
            IngestionRequest(
                source=source,
                engine="tributo.ray_data",
                transforms=request.dataset.filters,
                read_options=ReadOptions(
                    batch_size=1,
                    concurrency=1,
                    target_parallelism=1 if target.dialect == "doris" else None,
                ),
            ),
            runtime_context=IngestionRuntimeContext(
                distribution_probe=ray_worker_distribution_probe,
                require_worker_validation=True,
            ),
        ) as opened:
            opened.handle.dataset.take(1)
    except Exception as error:
        diagnostic = _diagnose_failure(
            error, stage="dataset_read", category="data_source"
        )
        return evidence.model_copy(
            update={"reason": f"Worker read failed. {diagnostic.format()}"}
        )
    return evidence.model_copy(update={"read": True})


def main() -> None:
    import ray

    try:
        request = ProbeRequest.model_validate_json(
            os.environ["TRIBUTO_PLATFORM_PROBE_REQUEST"]
        )
        deployment = read_deployment(os.environ["TRIBUTO_PLATFORM_CONFIG"])
        ray.init(address="auto")
        result = inspect_worker(request, deployment)
    except PlatformError as exc:
        result = ProbeEvidence(observed_at=datetime.now(UTC), reason=str(exc))
    except Exception:
        result = ProbeEvidence(
            observed_at=datetime.now(UTC), reason="Worker probe failed."
        )
    print(_RECEIPT + result.model_dump_json(), flush=True)


if __name__ == "__main__":
    main()
