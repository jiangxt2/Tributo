"""Exercise source discovery and a real Ray Jobs read against a seeded source."""

import json
import os
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import pytest
from ray.cluster_utils import Cluster
from tributo_server import source_metadata
from tributo_server.platform_probe import ProbeRequest, probe
from tributo_server.tributo_platform_worker.contracts import (
    DatasetInput,
    Deployment,
    PlatformError,
    SourceRevision,
)


def test_metadata_and_worker_read_have_separate_authorization(monkeypatch):
    deployment = Deployment.model_validate_json(os.environ["TRIBUTO_PLATFORM_CONFIG"])
    dataset_table = os.environ["TRIBUTO_TEST_PLATFORM_TABLE"]
    source = deployment.sources["readable"]
    source_metadata.check_connection(source)
    assert dataset_table in source_metadata.list_tables(source)
    if os.environ.get("TRIBUTO_TEST_PLATFORM_WIDE") == "1":
        with pytest.raises(PlatformError, match="Narrow the search"):
            source_metadata.list_columns(source, dataset_table)
    assert {"row_id", "signal"} == {
        column.name
        for column in source_metadata.list_columns(
            source, dataset_table, selected=("row_id", "signal")
        )
    }

    assert dataset_table in source_metadata.list_tables(
        source, prefix=dataset_table[:3]
    )
    assert [
        column.name
        for column in source_metadata.list_columns(source, dataset_table, prefix="row_")
    ] == ["row_id"]
    assert [
        column.name
        for column in source_metadata.list_columns(
            source, dataset_table, selected=("signal",)
        )
    ] == ["signal"]

    ray_dir = tempfile.mkdtemp(prefix="t304-", dir="/tmp")
    monkeypatch.setenv("RAY_TMPDIR", ray_dir)
    print(f"Ray logs: {ray_dir}/ray")
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    cluster = Cluster(shutdown_at_exit=False)
    try:
        cluster.add_node(
            num_cpus=2,
            include_dashboard=True,
            dashboard_port=0,
            dashboard_host="127.0.0.1",
            node_ip_address="127.0.0.1",
            temp_dir=str(Path(ray_dir) / "ray"),
        )
        payload = DatasetInput(
            table=dataset_table,
            name="Platform input",
            source_revision=uuid4(),
            columns=("row_id", "signal"),
            filters={"steps": [{"type": "filter_eq", "column": "row_id", "value": 1}]},
        )
        results = {}
        for target in ("readable", "no_read"):
            pinned = SourceRevision(
                id=uuid4(),
                revision=payload.source_revision,
                target=target,
                name=target,
                target_config=deployment.sources[target],
            )
            evidence = probe(
                f"http://{cluster.webui_url}",
                ProbeRequest(
                    project=deployment.project,
                    instance=os.environ["TRIBUTO_PLATFORM_INSTANCE"],
                    environment=os.environ["TRIBUTO_PLATFORM_ENVIRONMENT"],
                    source=pinned,
                    dataset=payload,
                ),
            )
            results[target] = evidence.model_dump(mode="json")
        print(json.dumps(results, indent=2))
        assert results["readable"]["read"], results["readable"]
        assert results["readable"]["packages"][f"ray-{source.dialect}"]
        assert not results["no_read"]["read"], results["no_read"]
        assert results["no_read"]["reason"].startswith("Worker read failed")
    finally:
        cluster.shutdown()


def test_algorithm_probe_detects_a_missing_dependency_on_another_ray_node(monkeypatch):
    import ray
    from tributo_server.tributo_platform_worker import __main__ as worker

    ray_dir = tempfile.mkdtemp(prefix="t311-", dir="/tmp")
    monkeypatch.setenv("RAY_TMPDIR", ray_dir)
    monkeypatch.setenv("RAY_USAGE_STATS_ENABLED", "0")
    print(f"Ray dependency probe logs: {ray_dir}/ray")
    cluster = Cluster(shutdown_at_exit=False)
    try:
        head = cluster.add_node(
            num_cpus=1,
            include_dashboard=False,
            node_ip_address="127.0.0.1",
            temp_dir=str(Path(ray_dir) / "ray"),
        )
        other = cluster.add_node(num_cpus=1, node_ip_address="127.0.0.1")
        ray.init(address=cluster.address, log_to_driver=False)
        node_ids = (head.node_id, other.node_id)
        assert len(set(node_ids)) == 2

        def make_environment_check(missing_on):
            def check(algorithm):
                import ray

                from tributo.algorithms import validate_worker_environment
                from tributo.algorithms.api import (
                    AlgorithmDependencyError,
                    EnvironmentSpec,
                )

                assert algorithm == "xgboost"
                node_id = ray.get_runtime_context().get_node_id()
                dependencies = ("tributo",)
                if node_id == missing_on:
                    dependencies += ("tributo-test-missing-worker-requirement",)
                try:
                    return validate_worker_environment(
                        EnvironmentSpec(
                            environment_id="tributo.platform.test",
                            dependencies=dependencies,
                        )
                    )
                except AlgorithmDependencyError:
                    return None

            return check

        monkeypatch.setattr(
            worker, "_algorithm_environment", make_environment_check(None)
        )
        assert worker._worker_algorithm_dependency(node_ids) == "verified"

        monkeypatch.setattr(
            worker, "_algorithm_environment", make_environment_check(other.node_id)
        )
        assert (
            worker._worker_algorithm_dependency(node_ids) == "missing_or_incompatible"
        )
    finally:
        ray.shutdown()
        cluster.shutdown()
