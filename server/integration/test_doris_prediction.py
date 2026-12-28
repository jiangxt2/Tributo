"""Run Studio with an isolated, pre-provisioned Doris output per runtime."""

import asyncio
import json
import os
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import ray
from ray._private import ray_constants
from ray.cluster_utils import Cluster
from tributo_server.app import create_app
from tributo_server.local import local_workspace
from tributo_server.model_api import ModelRegistration, register_model
from tributo_server.run_store import TERMINAL, AttemptSpec, RunStore
from tributo_server.tributo_platform_worker.contracts import (
    PredictionStorage,
    RuntimeProfile,
)
from tributo_server.tributo_platform_worker.destinations import _database
from tributo_server.tributo_platform_worker.training import (
    TrainingExecution,
    TrainingReceipt,
)

from tributo.algorithms.builtin.classical.unsupervised_exporter import (
    export_kmeans_model,
)
from tributo.algorithms.builtin.classical.unsupervised_models import KMeansModel
from tributo.exporting.models import BundleRef


def _register(store, profile, root):
    # Publish a real scalar-output Bundle without training a model on the cluster.
    run, attempt = uuid4(), uuid4()
    config = {"output": {"bundle_uri": str(root / "models")}}
    plan = SimpleNamespace(
        algorithm_config=config,
        runtime=SimpleNamespace(distribution_digest=None),
        resolution=SimpleNamespace(algorithm="kmeans"),
    )
    model = KMeansModel(np.array([[0.0, 0.0], [1.0, 1.0]]), ("a", "b"), 1, "kmeans")
    outputs = export_kmeans_model(model=model, plan=plan, run_id=str(run)).outputs
    bundle = BundleRef(
        canonical_uri=outputs["bundle_uri"],
        bundle_id=outputs["bundle_id"],
        manifest_sha256=outputs["manifest_sha256"],
    )
    identity = {
        "run_id": run,
        "attempt_id": attempt,
        "submission_id": "fixture",
        "request_digest": "a" * 64,
    }
    execution = TrainingExecution(
        **identity,
        project=store.project,
        algorithm="kmeans",
        config=config,
        workers=1,
        cpus_per_worker=1,
        profile=profile,
        cluster_id="fixture",
    )
    runs = RunStore(store)
    runs.create(
        run,
        "fixture",
        execution.request_digest,
        {},
        AttemptSpec(attempt, "fixture", execution.model_dump(mode="json")),
    )
    receipt = TrainingReceipt(
        **identity, status="succeeded", sdk_version="fixture", bundle=bundle
    )
    runs.complete_check(
        runs.claim(timedelta(minutes=1)),
        "succeeded",
        receipt=receipt.model_dump(mode="json"),
    )
    return register_model(store, ModelRegistration(run_id=run, attempt_id=attempt))[
        "id"
    ]


@pytest.mark.asyncio
@pytest.mark.timeout(240)
@pytest.mark.parametrize("mode", ["local", "cluster"])
async def test_direct_prediction(tmp_path, monkeypatch, mode, request):
    output = json.loads(os.environ["TRIBUTO_TEST_DORIS_OUTPUTS"])[mode]
    monkeypatch.setenv("TRIBUTO_STUDIO_DORIS_OUTPUTS", json.dumps({"scores": output}))
    with local_workspace(tmp_path, False) as (store, deployment, runtime):
        target = deployment.clusters["local"]
        cluster = None
        if mode == "cluster":
            target = target.model_copy(
                update={
                    "kind": "ray_cluster",
                    "prediction": PredictionStorage(
                        root=str(tmp_path / "receipts"), read_roots=(str(tmp_path),)
                    ),
                }
            )
            deployment.clusters.clear()
            deployment.clusters["remote"] = target
        monkeypatch.setenv("TRIBUTO_PLATFORM_CONFIG", deployment.model_dump_json())
        monkeypatch.setenv("TRIBUTO_PLATFORM_INSTANCE", target.instance)
        monkeypatch.setenv("TRIBUTO_PLATFORM_ENVIRONMENT", target.environment)
        try:
            if mode == "cluster":
                cluster = Cluster(shutdown_at_exit=False)
                cluster.add_node(
                    num_cpus=0,
                    include_dashboard=True,
                    dashboard_port=0,
                    dashboard_host="127.0.0.1",
                    node_ip_address="127.0.0.1",
                )
                cluster.add_node(num_cpus=4, node_ip_address="127.0.0.1")
                cluster.wait_for_nodes()
                deployment.clusters["remote"] = target.model_copy(
                    update={"dashboard": "http://" + cluster.webui_url}
                )
                saved = store.save(
                    "profile",
                    {
                        "target": "remote",
                        "name": "Ray",
                        "instance": target.instance,
                        "environment": target.environment,
                        "kind": "ray_cluster",
                    },
                )
            else:
                runtime.start()
                # Keep the Ray reaper pipe alive until local_workspace closes Ray.
                for info in ray._private.worker._global_node.all_processes.get(
                    ray_constants.PROCESS_TYPE_REAPER, ()
                ):
                    if info.process.stdin is not None:
                        request.addfinalizer(info.process.stdin.close)
                saved = store.list("profile")[0]
            profile = RuntimeProfile.model_validate(saved)
            model = _register(store, profile, tmp_path)
            path = tmp_path / "input.parquet"
            pq.write_table(
                pa.table({"row_id": [1, 2], "a": [0.0, 1.0], "b": [0.25, 1.0]}), path
            )
            body = {
                "request_key": uuid4().hex,
                "model_version": str(model),
                "profile_revision": str(profile.revision),
                "input_path": str(path),
                "doris_output": "scores",
                "input_binding": {
                    "passthrough_columns": ["row_id"],
                    "tensors": [
                        {
                            "tensor_name": "float_input",
                            "columns": ["a", "b"],
                            "dtype": "float32",
                        }
                    ],
                },
                "output_binding": {
                    "tensors": [
                        {"tensor_name": name, "column": name, "semantic": "tensor"}
                        for name in ("label", "distance")
                    ]
                },
            }
            app = create_app(
                "",
                store=store,
                deployment=deployment,
                local_preview=True,
                start_runtime=None if cluster else runtime.start,
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost/api/platform/",
            ) as client:
                denied = await client.post(
                    "predictions/validate", json={**body, "doris_output": "unknown"}
                )
                assert denied.status_code == 403, denied.text
                submitted = await client.post("predictions", json=body)
                assert submitted.status_code == 202, submitted.text
                run = submitted.json()["id"]
                route = "predictions/" + run
                deadline = time.monotonic() + 160
                while True:
                    if cluster:
                        await asyncio.to_thread(runtime.controller.check_one)
                    row = (
                        (await client.get(route))
                        .raise_for_status()
                        .json()["attempts"][0]
                    )
                    if row["state"] in TERMINAL:
                        break
                    assert time.monotonic() < deadline, row
                    await asyncio.sleep(1)
                assert row["state"] == "succeeded", row
                assert row["result"] == {"doris_output": "scores", "rows": 2}
                saved = RunStore(store, kind="prediction").read(UUID(run))[1][0]
                assert (
                    saved["receipt"]["sink"]["metadata"]["binding_id"]
                    == "tributo.ray.doris"
                )
                directory = Path(saved["execution"]["receipt_uri"])
                assert (directory / "receipt.json").is_file()
                assert not (directory / "fragments.json").exists()
                assert not list(directory.glob("*.parquet"))
                assert (
                    await client.get(route + "/attempts/" + row["id"] + "/preview")
                ).status_code == 422
                assert (await client.post("predictions", json=body)).json() == {
                    "id": run
                }
                assert (
                    await client.post("predictions/validate", json=body)
                ).status_code == 422
            table = target.doris_outputs["scores"]
            with _database(table) as db, db.cursor() as cursor:
                cursor.execute(f"SELECT * FROM `{table.table}` ORDER BY row_id")
                np.testing.assert_allclose(
                    cursor.fetchall(), [(1, 0, 0.0625), (2, 1, 0.0)]
                )
        finally:
            if cluster:
                runtime.controller.close()
                cluster.shutdown()
