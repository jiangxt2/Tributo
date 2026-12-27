"""Exercise the two opt-in prediction targets against the Studio OLAP fixtures."""

import asyncio
import os
import secrets
import socket
import time
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import numpy as np
import pyarrow.parquet as pq
import pytest
from ray.cluster_utils import Cluster
from tributo_server.app import create_app
from tributo_server.platform_store import PlatformStore, migrate, postgres_engine
from tributo_server.run_store import TERMINAL, RunStore
from tributo_server.training_controller import TrainingController
from tributo_server.tributo_platform_worker.contracts import Deployment
from tributo_server.tributo_platform_worker.prediction import PredictionExecution
from tributo_server.tributo_platform_worker.result_storage import reader


def _port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@pytest.fixture(scope="module")
def cluster_workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("cluster")
    metadata = postgres_engine(os.environ["TRIBUTO_TEST_PLATFORM_POSTGRES"])
    migrate(metadata)
    project = "batch_" + uuid4().hex
    base = {
        "instance": "two-nodes",
        "environment": "studio-cpu",
        "kind": "ray_cluster",
        "dashboard": "http://127.0.0.1",
    }
    bucket = "s3://tributo-studio/" + project
    deployment = Deployment.model_validate(
        {
            "project": project,
            "clusters": {
                k: {
                    **base,
                    "prediction": {
                        "read_roots": [bucket + "/models", str(root / "shared")],
                        **(
                            {"root": bucket + "/results", "storage_profile": "MINIO"}
                            if k == "objects"
                            else {"root": str(root / "shared")}
                        ),
                    },
                }
                for k in ("shared", "objects")
            },
            "sources": {
                dialect: {
                    "dialect": dialect,
                    "host": "127.0.0.1",
                    "database": "studio",
                    "port": port,
                    "metadata_ref": dialect.upper(),
                    "worker_ref": dialect.upper(),
                    **({"http_port": 18030} if dialect == "doris" else {}),
                }
                for dialect, port in (("doris", 19030), ("clickhouse", 18123))
            },
        }
    )
    with pytest.MonkeyPatch.context() as env:
        env.setenv("TRIBUTO_PLATFORM_CONFIG", deployment.model_dump_json())
        env.setenv("TRIBUTO_PLATFORM_INSTANCE", base["instance"])
        env.setenv("TRIBUTO_PLATFORM_ENVIRONMENT", base["environment"])
        env.setenv("RAY_USAGE_STATS_ENABLED", "0")
        ray_root = Path(os.environ["TRIBUTO_TEST_RAY_TMPDIR"])
        env.setenv("RAY_TMPDIR", str(ray_root))
        cluster = Cluster(shutdown_at_exit=False)
        try:
            cluster.add_node(
                num_cpus=3,
                include_dashboard=True,
                dashboard_port=0,
                dashboard_agent_listen_port=_port(),
                dashboard_host="127.0.0.1",
                node_ip_address="127.0.0.1",
                temp_dir=str(ray_root / "ray"),
            )
            cluster.add_node(
                num_cpus=3,
                node_ip_address="127.0.0.1",
                dashboard_agent_listen_port=_port(),
            )
            cluster.wait_for_nodes()
            for key, target in deployment.clusters.items():
                deployment.clusters[key] = target.model_copy(
                    update={"dashboard": "http://" + cluster.webui_url}
                )
            yield (
                PlatformStore(metadata, project),
                deployment,
                root,
                bucket,
                cluster.address,
            )
        finally:
            cluster.shutdown()
            metadata.dispose()


@pytest.mark.asyncio
@pytest.mark.timeout(600)
async def test_cluster_prediction(cluster_workspace):
    store, deployment, root, bucket, address = cluster_workspace
    token = secrets.token_urlsafe(18)
    app = create_app(token, store=store, deployment=deployment)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://localhost/api/platform/",
        headers={"Authorization": "Bearer " + token},
    ) as client:

        async def create(path, payload):
            response = await client.post(path, json=payload)
            assert response.is_success, (path, response.text)
            return response.json()

        async def wait(route):
            controller = TrainingController(RunStore(store), deployment)
            deadline = time.monotonic() + 240
            state = None
            while time.monotonic() < deadline:
                await asyncio.to_thread(controller.check_one)
                row = (await client.get(route)).raise_for_status().json()["attempts"][0]
                if row["state"] != state:
                    state = row["state"]
                    print(route, state, flush=True)
                if state in TERMINAL:
                    assert state == "succeeded", (
                        row.get("diagnostic"),
                        row.get("first_error"),
                        row.get("submission_id"),
                    )
                    return row
                await asyncio.sleep(1)
            pytest.fail("Timed out with state " + str(state))

        profiles = {
            key: (await create("profiles", {"target": key, "name": key}))["revision"]
            for key in deployment.clusters
        }
        sources = {
            key: (await create("sources", {"target": key, "name": key}))["revision"]
            for key in deployment.sources
        }

        def select(dialect, table):
            return {"revision": sources[dialect], "resource": table, "managed": True}

        features = ["aspect", "slope"]
        config = {
            "data": {"label_col": "label"},
            "model": {"objective": "binary:logistic"},
            "training": {"num_rounds": 3},
            "ray": {"storage_path": str(root / "checkpoints")},
            "output": {"bundle_uri": bucket + "/models", "storage_profile": "MINIO"},
        }
        run = await create(
            "runs",
            {
                "request_key": uuid4().hex,
                "algorithm": "xgboost",
                "config": config,
                "profile_revision": profiles["objects"],
                "workers": 2,
                "cpus_per_worker": 2,
                "sdk_inputs": {
                    "train": {
                        "connection": select("doris", "train"),
                        "features": features,
                        "label": "label",
                    }
                },
            },
        )
        attempt = await wait("runs/" + run["id"])
        nodes = {
            w["node_id"] for w in attempt["receipt"]["execution_receipt"]["workers"]
        }
        assert len(nodes) == 2
        print("training node IDs", sorted(nodes), flush=True)
        model = await create(
            "models", {"run_id": run["id"], "attempt_id": attempt["id"]}
        )
        outputs = [f["name"] for f in model["output_signature"]["output_fields"]]
        from tributo.exporting.runtime import BundleModelLoader

        original = pq.read_table(
            Path(os.environ["TRIBUTO_TEST_RAY_TMPDIR"]) / "oracle.parquet"
        ).sort_by("row_id")
        matrix = np.column_stack(
            [original[name].to_numpy() for name in features]
        ).astype(np.float32)
        with BundleModelLoader().open(
            model["bundle"]["canonical_uri"],
            expected_manifest_sha256=model["bundle"]["manifest_sha256"],
            storage_profile="MINIO",
            use_case="batch",
        ) as runtime:
            reference = runtime.predict(
                {model["input_signature"]["input_fields"][0]["name"]: matrix}
            )
        expected = None
        for profile, dialect in (("objects", "doris"), ("shared", "clickhouse")):
            started = time.monotonic()
            body = {
                "profile_revision": profiles[profile],
                "request_key": uuid4().hex,
                "model_version": model["id"],
                "connection": select(dialect, "inference"),
                "resources": {"concurrency": 2},
                "input_binding": {
                    "tensors": [
                        {
                            "tensor_name": model["input_signature"]["input_fields"][0][
                                "name"
                            ],
                            "columns": features,
                            "dtype": "float32",
                        }
                    ],
                    "passthrough_columns": ["row_id"],
                },
                "output_binding": {
                    "preserve_features": True,
                    "tensors": [
                        {"tensor_name": name, "column": name, "semantic": "score"}
                        for name in outputs
                    ],
                },
            }
            submission = await create("predictions", body)
            assert submission == await create("predictions", body)
            route = "predictions/" + submission["id"]
            finished = await wait(route)
            result = finished["result"]
            print(
                dialect,
                profile,
                result["rows"],
                "rows",
                round(time.monotonic() - started, 2),
                "seconds",
                flush=True,
            )
            saved = RunStore(store, kind="prediction").read(UUID(submission["id"]))[1][
                0
            ]
            job = PredictionExecution.model_validate(saved["execution"])
            assert result["directory"].startswith(
                bucket + "/results/" if profile == "objects" else str(root / "shared")
            )
            pieces = []
            for fragment in result["fragments"]:
                with reader(job.output, fragment) as stream:
                    pieces.append(pq.ParquetFile(stream).read())
            import pyarrow as pa

            table = pa.concat_tables(pieces).sort_by("row_id")
            ids = table["row_id"].to_pylist()
            assert ids == original["row_id"].to_pylist()
            for name in outputs:
                np.testing.assert_allclose(
                    table[name].to_pylist(), reference[name], rtol=1e-6, atol=1e-7
                )
            assert (
                len(set(ids))
                == result["rows"]
                == int(os.environ["TRIBUTO_TEST_INFERENCE_ROWS"])
            )
            fresh = create_app(token, store=store, deployment=deployment)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=fresh),
                base_url=client.base_url,
                headers={"Authorization": "Bearer " + token},
            ) as reopened:
                preview = await reopened.get(
                    route + "/attempts/" + finished["id"] + "/preview"
                )
                assert preview.raise_for_status().json()["columns"] == outputs
            if expected is None:
                expected = table
            else:
                assert ids == expected["row_id"].to_pylist()
                for feature in features:
                    np.testing.assert_array_equal(
                        table[feature].to_numpy().astype(np.float32),
                        expected[feature].to_numpy().astype(np.float32),
                        err_msg=f"Model input differs for {feature}",
                    )
                for name in outputs:
                    np.testing.assert_allclose(
                        table[name].to_pylist(),
                        expected[name].to_pylist(),
                        rtol=1e-6,
                        atol=1e-7,
                    )

        await asyncio.to_thread(
            _check_placement, address, root, job, original, reference
        )


def _check_placement(address, root, job, original, reference):
    """Use many blocks to exercise the same model and distributed sink on both nodes."""
    import ray
    from tributo_server.tributo_platform_worker.prediction import ClusterParquetDatasink

    from tributo.inference import KernelBatchPredictor, resolve_inference
    from tributo.runtime import default_model_kernel_provider

    class ObservedPredictor(KernelBatchPredictor):
        def __call__(self, batch):
            result = super().__call__(batch)
            (root / ("actor-" + ray.get_runtime_context().get_node_id())).touch()
            return result

    class ObservedSink(ClusterParquetDatasink):
        def write(self, blocks, ctx):
            result = super().write(blocks, ctx)
            (root / ("writer-" + ray.get_runtime_context().get_node_id())).touch()
            return result

    output = root / "placement"
    output.mkdir()
    plan = resolve_inference(job.request)
    factory = default_model_kernel_provider().prediction_factory(plan.model)
    try:
        ray.init(address=address)
        blocks = [original.slice(i, 32) for i in range(0, len(original), 32)]
        # Each logical node has three CPUs, so two two-CPU actors cannot colocate.
        predictions = ray.data.from_arrow(blocks).map_batches(
            ObservedPredictor,
            fn_constructor_args=(
                factory,
                job.request.input_binding,
                job.request.output_binding,
            ),
            batch_size=32,
            batch_format="numpy",
            num_cpus=2,
            compute=ray.data.ActorPoolStrategy(size=2, max_tasks_in_flight_per_actor=1),
        )
        writer = ObservedSink(output, "zstd")
        assert writer.supports_distributed_writes
        predictions.write_datasink(writer)
        nodes = {p.name.removeprefix("actor-") for p in root.glob("actor-*")}
        writers = {p.name.removeprefix("writer-") for p in root.glob("writer-*")}
        print(
            "prediction node IDs",
            sorted(nodes),
            "writer node IDs",
            sorted(writers),
            flush=True,
        )
        assert len(nodes) == 2 and writers and writers <= nodes
        saved = pq.read_table(
            [str(output / f.name) for f in writer.manifest.fragments]
        ).sort_by("row_id")
        assert saved["row_id"].to_pylist() == original["row_id"].to_pylist()
        for name, values in reference.items():
            np.testing.assert_allclose(
                saved[name].to_pylist(), values, rtol=1e-6, atol=1e-7
            )
    finally:
        ray.shutdown()
