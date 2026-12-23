"""Exercise Studio's local-file training submission through a single Ray node."""

import asyncio
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from ray.cluster_utils import Cluster
from tributo_server.app import create_app
from tributo_server.platform_store import PlatformStore, migrate, postgres_engine
from tributo_server.run_store import RunStore
from tributo_server.training_controller import TrainingController
from tributo_server.tributo_platform_worker.contracts import Deployment, ProfileInput

from tributo.exporting.bundle_reader import BundleReader
from tributo.exporting.models import BundleRef


@pytest.fixture(scope="module")
def deployment():
    port = os.environ.get("TRIBUTO_TEST_PLATFORM_CLICKHOUSE_PORT")
    sources = {}
    if port:
        sources["events"] = {
            "dialect": "clickhouse",
            "host": "127.0.0.1",
            "port": int(port),
            "database": "default",
            "metadata_ref": "reader",
            "worker_ref": "reader",
        }
    original = Deployment.model_validate(
        {
            "project": f"local_{uuid4().hex}",
            "sources": sources,
            "clusters": {
                "cpu": {
                    "dashboard": "http://127.0.0.1",
                    "instance": "local-demo",
                    "environment": "host-cpu",
                }
            },
        }
    )
    ray_dir = os.environ["TRIBUTO_TEST_RAY_TMPDIR"]
    with pytest.MonkeyPatch.context() as env:
        env.setenv("RAY_TMPDIR", ray_dir)
        env.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
        env.setenv("TRIBUTO_PLATFORM_CONFIG", original.model_dump_json())
        env.setenv("TRIBUTO_PLATFORM_INSTANCE", "local-demo")
        env.setenv("TRIBUTO_PLATFORM_ENVIRONMENT", "host-cpu")
        cluster = Cluster(shutdown_at_exit=False)
        try:
            cluster.add_node(
                num_cpus=3,
                include_dashboard=True,
                dashboard_port=0,
                dashboard_host="127.0.0.1",
                node_ip_address="127.0.0.1",
                temp_dir=str(Path(ray_dir) / "ray"),
            )
            target = original.clusters["cpu"].model_copy(
                update={"dashboard": f"http://{cluster.webui_url}"}
            )
            yield original.model_copy(update={"clusters": {"cpu": target}})
        finally:
            cluster.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "algorithm",
    ["xgboost", pytest.param("x_learner", marks=pytest.mark.timeout(540))],
)
async def test_studio_training_delivers_local_file_bundle(
    deployment, tmp_path, algorithm
):
    source = tmp_path / "train.parquet"
    pq.write_table(
        pa.table(
            {
                "signal": [float(index % 31) for index in range(128)],
                "secondary": [float(index % 23) for index in range(128)],
                "row_id": list(range(128)),
                "treatment": [index % 2 for index in range(128)],
                "label": [(index // 2) % 2 for index in range(128)],
            }
        ),
        source,
    )
    bundle_path = str(tmp_path / "bundle")
    train_path = str(tmp_path / "checkpoints")
    engine = postgres_engine(os.environ["TRIBUTO_TEST_PLATFORM_POSTGRES"])
    try:
        migrate(engine)
        platform = PlatformStore(engine, deployment.project)
        controller = TrainingController(RunStore(platform), deployment)
        app = create_app("test-token", store=platform, deployment=deployment)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": "Bearer test-token"},
        ) as client:

            async def create(path, body):
                response = await client.post(f"/api/platform/{path}", json=body)
                assert response.is_success, response.text
                return response.json()

            profile = (
                (
                    await client.post(
                        "/api/platform/profiles",
                        json=ProfileInput(name="Demo CPU", target="cpu").model_dump(),
                    )
                )
                .raise_for_status()
                .json()
            )
            config = {
                "data": {"label_col": "label"},
                "model": {"objective": "binary:logistic"},
                "training": {"num_rounds": 3},
                "ray": {"storage_path": train_path},
                "output": {"bundle_uri": bundle_path},
            }
            features = ["signal", "secondary"]
            if algorithm == "x_learner":
                features.extend(("row_id", "treatment"))
                config.update(
                    data={
                        "feature_columns": ["signal", "secondary"],
                        "treatment_col": "treatment",
                        "outcome_col": "label",
                        "identity_col": "row_id",
                    },
                    model={"outcome": {}, "effect": {}, "propensity": {}},
                    training={"cross_fit_folds": 2, "num_rounds": 3},
                )
            request = {
                "request_key": uuid4().hex,
                "algorithm": algorithm,
                "profile_revision": profile["revision"],
                "sdk_inputs": {
                    "train": {
                        "ingestion": {
                            "source": {"type": "parquet", "path": str(source)},
                            "engine": "tributo.ray_data",
                        },
                        "features": features,
                        "label": "label",
                    }
                },
                "config": config,
                "workers": 1,
                "cpus_per_worker": 1,
            }
            if algorithm == "x_learner" and "events" in deployment.sources:
                connection = await create(
                    "sources", {"name": "Fixture", "target": "events"}
                )
                dataset = await create(
                    "datasets",
                    {
                        "name": "Local uplift data",
                        "source_revision": connection["revision"],
                        "table": "training_fixture",
                        "columns": [*features, "label"],
                    },
                )
                binding = await create(
                    "bindings",
                    {
                        "workflow": algorithm,
                        "roles": {
                            "train": {
                                "revision": dataset["revision"],
                                "features": ["signal", "secondary"],
                                "label": "label",
                                "identity": "row_id",
                                "treatment": "treatment",
                            }
                        },
                    },
                )
                request.pop("sdk_inputs")
                request["binding_revision"] = binding["revision"]
            run = (
                (await client.post("/api/platform/runs", json=request))
                .raise_for_status()
                .json()
            )
            duplicate = (
                (await client.post("/api/platform/runs", json=request))
                .raise_for_status()
                .json()
            )
            assert duplicate == run
            # Two X-Learner folds and the final fit each run five SDK stages.
            # A single local Worker starts a fresh Ray Train group per stage.
            deadline = time.monotonic() + (420 if algorithm == "x_learner" else 120)
            path = f"/api/platform/runs/{run['id']}"
            while True:
                await asyncio.to_thread(controller.check_one)
                detail = (await client.get(path)).raise_for_status().json()
                attempt = detail["attempts"][0]
                if attempt["state"] in {
                    "succeeded",
                    "failed",
                    "result_unconfirmed",
                    "cancelled",
                }:
                    break
                if time.monotonic() >= deadline:
                    pytest.fail(f"Local training did not finish: {attempt['state']}")
                await asyncio.sleep(1)
            assert attempt["state"] == "succeeded", attempt["diagnostic"]
            assert attempt["bundle_root"] == bundle_path
            assert attempt["storage_path"] == train_path
            receipt = attempt["receipt"]
            assert receipt["attempt_id"] == attempt["id"]
            assert len(receipt["execution_receipt"]["workers"]) == 1
            ref = BundleRef.model_validate(receipt["bundle"])
            assert Path(ref.canonical_uri.removeprefix("file://")).parent == Path(
                bundle_path
            )
            with BundleReader().open_artifact(ref, role="inference"):
                pass
            assert Path(train_path).is_dir()
    finally:
        engine.dispose()
