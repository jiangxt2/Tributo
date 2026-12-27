"""One isolated Studio session from a customer's own CSV to portable predictions."""

import asyncio
import json
import subprocess
import time
from uuid import uuid4

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
import pytest
from tributo_server import catalog
from tributo_server.app import create_app
from tributo_server.local import local_workspace

from tributo.config import AlgorithmExecutionConfig
from tributo.inference.contracts import InferenceRequest


@pytest.fixture
def owned_workspace(tmp_path, monkeypatch, request):
    import ray
    from ray._private import ray_constants

    if ray.is_initialized():
        raise RuntimeError("Studio must own the test runtime")
    with local_workspace(tmp_path, False) as workspace:
        store, deployment, runtime = workspace
        target = deployment.clusters["local"]
        monkeypatch.setenv("TRIBUTO_PLATFORM_CONFIG", deployment.model_dump_json())
        monkeypatch.setenv("TRIBUTO_PLATFORM_INSTANCE", target.instance)
        monkeypatch.setenv("TRIBUTO_PLATFORM_ENVIRONMENT", target.environment)
        runtime.start()
        # Keep the reaper pipe alive until Studio has shut down Ray on macOS.
        for info in ray._private.worker._global_node.all_processes.get(
            ray_constants.PROCESS_TYPE_REAPER, ()
        ):
            if info.process.stdin is not None:
                request.addfinalizer(info.process.stdin.close)
        yield workspace
    assert not ray.is_initialized()


def test_owned_runtime_stops(owned_workspace):
    import ray

    assert ray.is_initialized()
    assert owned_workspace[2].thread.is_alive()


@pytest.mark.asyncio
@pytest.mark.timeout(490)
async def test_local_csv_split_train_and_download(tmp_path, owned_workspace):
    path = tmp_path / "customers.csv"
    csv.write_csv(
        pa.table(
            {
                "customer_id": range(400),
                "calls": [i % 9 for i in range(400)],
                "tenure": [i % 13 for i in range(400)],
                "churn": [int(i % 9 > 4) for i in range(400)],
            }
        ),
        path,
    )
    store, deployment, runtime = owned_workspace

    async def exercise():
        app = create_app(
            "",
            store=store,
            deployment=deployment,
            local_preview=True,
            start_runtime=runtime.start,
            local_dir=tmp_path,
        )
        profile = str(store.list("profile")[0]["revision"])
        connection = str(store.list("connection")[0]["revision"])
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost/api/platform/",
        ) as client:

            async def post(route, body):
                response = await client.post(route, json=body)
                assert response.is_success, (route, response.text)
                return response.json()

            async def finish(route):
                deadline = time.monotonic() + 130
                while True:
                    attempt = (
                        (await client.get(route))
                        .raise_for_status()
                        .json()["attempts"][0]
                    )
                    if attempt["state"] == "succeeded":
                        return attempt
                    assert attempt["state"] not in (
                        "failed",
                        "cancelled",
                        "result_unconfirmed",
                    ), attempt
                    assert time.monotonic() < deadline, attempt
                    await asyncio.sleep(1)

            dataset = await post(
                "dataset-library",
                {
                    "name": "Customers",
                    "connection": {
                        "revision": connection,
                        "resource": path.name,
                        "format": "csv",
                    },
                    "columns": ["customer_id", "calls", "tenure", "churn"],
                    "features": ["calls", "tenure"],
                    "identity": "customer_id",
                    "label": "churn",
                },
            )
            split = await post(
                "dataset-library/" + dataset["revision"] + "/split", {"seed": 33}
            )
            assert sum(split["rows"].values()) == 400
            role_ids = {}
            for role, revision in split["revisions"].items():
                item = store.read("dataset_plan", revision)
                role_ids[role] = set(
                    pq.read_table(
                        tmp_path / item["definition"]["connection"]["resource"]
                    )["customer_id"].to_pylist()
                )
                assert len(role_ids[role]) == split["rows"][role]
            assert set.union(*role_ids.values()) == set(range(400))
            config = catalog.training_example(
                catalog.default_fit("logistic_regression")
            )
            config["output"]["bundle_uri"] = str(tmp_path / "bundles")
            request = {
                "algorithm": "logistic_regression",
                "request_key": uuid4().hex,
                "profile_revision": profile,
                "workers": 1,
                "cpus_per_worker": 1,
                "config": config,
                "sdk_inputs": {
                    "train": {
                        "dataset_revision": split["revisions"]["train"],
                        "features": ["calls", "tenure"],
                        "label": "churn",
                    }
                },
            }
            train = await post("runs", request)
            route = "runs/" + train["id"]
            attempt = await finish(route)
            url = route + "/attempts/" + attempt["id"] + "/configuration.json"
            portable = AlgorithmExecutionConfig.model_validate(
                (await client.get(url)).raise_for_status().json()
            )
            assert (
                portable.algorithm_config["output"]["bundle_uri"]
                != config["output"]["bundle_uri"]
            )
            assert portable.profile.value == "local"
            train_json = tmp_path / "training.json"
            train_json.write_text(portable.model_dump_json(exclude_none=True))
            subprocess.run(
                [
                    "tributo",
                    "algo",
                    "run",
                    "--master",
                    "local",
                    "--config",
                    str(train_json),
                ],
                check=True,
                timeout=130,
            )
            assert list(tmp_path.rglob("*-copy-*/**/manifest.json"))
            model = await post(
                "models", {"run_id": train["id"], "attempt_id": attempt["id"]}
            )
            input_name = model["input_signature"]["input_fields"][0]["name"]
            outputs = [f["name"] for f in model["output_signature"]["output_fields"]]
            prediction = await post(
                "predictions",
                {
                    "request_key": uuid4().hex,
                    "model_version": model["id"],
                    "profile_revision": profile,
                    "dataset_revision": split["revisions"]["test"],
                    "input_binding": {
                        "tensors": [
                            {
                                "tensor_name": input_name,
                                "columns": ["calls", "tenure"],
                                "dtype": "float32",
                            }
                        ],
                        "passthrough_columns": ["customer_id"],
                    },
                    "output_binding": {
                        "tensors": [
                            {"tensor_name": n, "column": n, "semantic": "score"}
                            for n in outputs
                        ]
                    },
                },
            )
            route = "predictions/" + prediction["id"]
            current = await finish(route)
            base = route + "/attempts/" + current["id"]
            response = await client.get(
                base + "/export",
                params={"format": "parquet", "column": ["customer_id", *outputs]},
            )
            table = pq.read_table(
                pa.BufferReader(response.raise_for_status().content)
            ).sort_by("customer_id")
            assert table["customer_id"].to_pylist() == sorted(role_ids["test"])
            raw = (
                (await client.get(base + "/configuration.json"))
                .raise_for_status()
                .json()
            )
            exported = InferenceRequest.model_validate(raw)
            assert exported.run_id is None
            profile_file = tmp_path / "inference.json"
            profile_file.write_text(json.dumps(raw))
            subprocess.run(
                [
                    "tributo",
                    "infer",
                    "--master",
                    "local",
                    "--config",
                    str(profile_file),
                    "--json",
                ],
                check=True,
                timeout=100,
            )
            expected = pq.read_table(exported.result_sink.uri).sort_by("customer_id")
            for name in ["customer_id", *outputs]:
                np.testing.assert_allclose(
                    table[name].to_pylist(),
                    expected[name].to_pylist(),
                    rtol=1e-6,
                    atol=1e-7,
                )

    await exercise()
