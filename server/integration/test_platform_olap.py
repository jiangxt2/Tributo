"""Exercise source discovery and a real Ray Jobs read against a seeded source."""

import json
import os
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

from ray.cluster_utils import Cluster
from tributo_server import source_metadata
from tributo_server.platform_probe import ProbeRequest, probe
from tributo_server.tributo_platform_worker.contracts import (
    DatasetInput,
    Deployment,
    SourceRevision,
)


def test_metadata_and_worker_read_have_separate_authorization(monkeypatch):
    deployment = Deployment.model_validate_json(os.environ["TRIBUTO_PLATFORM_CONFIG"])
    dataset_table = os.environ["TRIBUTO_TEST_PLATFORM_TABLE"]
    source = deployment.sources["readable"]
    source_metadata.check_connection(source)
    assert dataset_table in source_metadata.list_tables(source)
    assert {"row_id", "signal"} <= {
        column.name for column in source_metadata.list_columns(source, dataset_table)
    }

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
