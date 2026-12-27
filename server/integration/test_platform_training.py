"""Exercise Studio's local-file training submission through a single Ray node."""

import asyncio
import os
import socket
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np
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
from tributo.exporting.runtime import BundleModelLoader


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@pytest.fixture(scope="module")
def deployment(tmp_path_factory):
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
            "prediction_output": str(tmp_path_factory.mktemp("predictions")),
            "clusters": {
                "cpu": {
                    "dashboard": "http://127.0.0.1",
                    "instance": "local-demo",
                    "environment": "host-cpu",
                    "kind": "local",
                }
            },
        }
    )
    ray_dir = os.environ["TRIBUTO_TEST_RAY_TMPDIR"]
    with pytest.MonkeyPatch.context() as env:
        env.setenv("RAY_TMPDIR", ray_dir)
        env.setenv("RAY_USAGE_STATS_ENABLED", "0")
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
                dashboard_agent_listen_port=_free_port(),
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
            assert profile["kind"] == "local"
            assert profile["prediction_available"] is True
            config = {
                "data": {"label_col": "label"},
                "model": {"objective": "binary:logistic"},
                "training": {"num_rounds": 3},
                "ray": {"storage_path": train_path},
                "output": {"bundle_uri": bundle_path},
            }
            features = ["signal", "secondary"]
            if algorithm == "xgboost":
                config["output"]["explainability"] = {
                    "enabled": True,
                    "backend": "auto",
                }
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
            reader = BundleReader()
            with reader.open_artifact(ref, role="inference"):
                pass
            assert Path(train_path).is_dir()

            async def model_assets():
                response = await client.get(
                    "/api/platform/models/assets", params={"q": ref.bundle_id}
                )
                return response.raise_for_status().json()["items"]

            assets = await model_assets()
            assert len(assets) == 1
            assert assets[0]["bundle"] == receipt["bundle"]
            assert assets[0]["version_id"] is None
            assert assets[0]["training"] == config["training"]
            model_request = {"run_id": run["id"], "attempt_id": attempt["id"]}
            first, second = await asyncio.gather(
                create("models", model_request), create("models", model_request)
            )
            assert first["id"] == second["id"]
            assert first["batch_supported"]
            assert first["bundle"] == receipt["bundle"]
            alias = await client.put(
                "/api/platform/models/aliases/current", json={"version_id": first["id"]}
            )
            assert alias.raise_for_status().json() == {"version_id": first["id"]}
            assets = await model_assets()
            assert len(assets) == 1
            assert assets[0]["version_id"] == first["id"]
            assert assets[0]["aliases"] == ["current"]
            assert assets[0]["flavor"] == first["flavor"]

            manifest = reader.read_manifest(ref)
            test_path = tmp_path / "test.parquet"
            expected_ids = list(range(1000, 1016))
            pq.write_table(
                pa.table(
                    {
                        "row_id": expected_ids,
                        "treatment": [i % 2 for i in range(16)],
                        "outcome": [int(i % 2 and i >= 8) for i in range(16)],
                        "signal": pa.array(range(16), type=pa.float32()),
                        "secondary": pa.array(reversed(range(16)), type=pa.float32()),
                    }
                ),
                test_path,
            )
            input_name = manifest.input_signature.input_fields[0].name
            output_names = [
                field.name for field in manifest.output_signature.output_fields
            ]
            prediction = await create(
                "predictions",
                {
                    "request_key": uuid4().hex,
                    "profile_revision": profile["revision"],
                    "alias": "current",
                    "input_path": str(test_path),
                    **(
                        {
                            "label_column": "outcome",
                            "evaluation_id": "row_id",
                            "treatment_column": "treatment",
                        }
                        if algorithm == "x_learner"
                        else {}
                    ),
                    "input_binding": {
                        "tensors": [
                            {
                                "tensor_name": input_name,
                                "columns": ["signal", "secondary"],
                                "dtype": "float32",
                            }
                        ],
                        "passthrough_columns": ["row_id"],
                    },
                    "output_binding": {
                        "tensors": [
                            {"tensor_name": name, "column": name, "semantic": "score"}
                            for name in output_names
                        ]
                    },
                },
            )
            controller = TrainingController(RunStore(platform), deployment)
            deadline = time.monotonic() + 90
            while True:
                await asyncio.to_thread(controller.check_one)
                result = (
                    (await client.get(f"/api/platform/predictions/{prediction['id']}"))
                    .raise_for_status()
                    .json()
                )
                current = result["attempts"][0]
                if current["state"] in (
                    "succeeded",
                    "failed",
                    "result_unconfirmed",
                    "cancelled",
                ):
                    break
                assert time.monotonic() < deadline, current
                await asyncio.sleep(1)
            assert result["model_version"] == first["id"]
            assert current["state"] == "succeeded", current
            output = current["result"]
            assert output["rows"] == len(expected_ids)
            table = pq.read_table(
                [Path(output["directory"]) / name for name in output["fragments"]]
            )
            assert sorted(table["row_id"].to_pylist()) == expected_ids
            assert set(output_names) <= set(table.column_names)
            inputs = pq.read_table(test_path)
            feature_matrix = np.column_stack([inputs["signal"], inputs["secondary"]])
            ordered = table.sort_by("row_id")
            with BundleModelLoader().open(
                ref.canonical_uri,
                expected_manifest_sha256=ref.manifest_sha256,
                use_case="batch",
            ) as runtime:
                expected = runtime.predict({input_name: feature_matrix})
            for name in output_names:
                np.testing.assert_allclose(
                    np.asarray(ordered[name].to_pylist()),
                    expected[name],
                    rtol=1e-6,
                    atol=1e-7,
                )
            if algorithm == "x_learner":
                assert len(output_names) == 7
                assert all(-1 <= value <= 1 for value in table["cate"].to_pylist())
                assert (
                    sum(row["count"] for row in output["evaluation"]["cohorts"]) == 16
                )
                assert np.isfinite(output["evaluation"]["metrics"]["Qini"])
            else:
                assert first["tree_shap"]
                explain = {
                    "request_key": str(uuid4()),
                    "model_version": first["id"],
                    "run_id": prediction["id"],
                    "attempt_id": current["id"],
                    "rows": 16,
                    "feature_values": True,
                }
                job = await create("explanations", explain)
                assert (await create("explanations", explain))["revision"] == job[
                    "revision"
                ]
                conflict = await client.post(
                    "/api/platform/explanations", json={**explain, "rows": 1}
                )
                assert conflict.status_code == 409
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    check = await client.get(
                        "/api/platform/explanations/" + job["revision"]
                    )
                    assert check.is_success, check.text
                    report = check.json()
                    if report["state"] not in ("pending", "running", "unconfirmed"):
                        break
                    await asyncio.sleep(1)
                assert report["state"] == "succeeded", report["state"]
                assert report["rows"] == 16
                assert report["exactness"] == "exact"
                pq.write_table(
                    inputs.set_column(
                        inputs.schema.get_field_index("signal"),
                        "signal",
                        pa.array([3.0] * 16, type=pa.float32()),
                    ),
                    test_path,
                )
                changed = await client.post(
                    "/api/platform/explanations",
                    json={**explain, "request_key": str(uuid4())},
                )
                assert changed.status_code == 409 and "source changed" in changed.text
                for group in report["outputs"].values():
                    assert set(group["importance"]) == set(features)
                    assert len(group["samples"]) == 16
                    for sample in group["samples"].values():
                        assert len(sample["features"]) == 2
                        assert all(v["value"] is not None for v in sample["features"])
                        if sample["prediction"] is not None:
                            assert sample["base"] + sum(
                                v["contribution"] for v in sample["features"]
                            ) == pytest.approx(sample["prediction"], abs=1e-5)
    finally:
        engine.dispose()


@pytest.mark.asyncio
@pytest.mark.timeout(360)
async def test_pu_roles_and_independent_labels(deployment, tmp_path):
    import secrets

    from tributo_server import catalog

    token = secrets.token_urlsafe(24)
    engine = postgres_engine(os.environ["TRIBUTO_TEST_PLATFORM_POSTGRES"])
    try:
        migrate(engine)
        project = deployment.model_copy(update={"project": deployment.project})
        store = PlatformStore(engine, project.project)
        controller = TrainingController(RunStore(store), project)
        app = create_app(token, store=store, deployment=project)
        train = tmp_path / "pu-train.parquet"
        test = tmp_path / "pu-test.parquet"
        for path, offset in ((train, 0), (test, 1024)):
            ids = np.arange(1024) + offset
            pq.write_table(
                pa.table(
                    {
                        "row_id": ids,
                        "f": (ids % 11 / 11).astype(np.float32),
                        "g": (ids % 19 / 19).astype(np.float32),
                        "observed": (ids % 4 == 0).astype(np.int64),
                        "actual": (ids % 2 == 0).astype(np.int64),
                    }
                ),
                path,
            )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost/api/platform/",
            headers={"Authorization": "Bearer " + token},
        ) as client:

            async def post(route, payload):
                resp = await client.post(route, json=payload)
                assert resp.is_success, resp.text
                return resp.json()

            async def wait(route):
                deadline = time.monotonic() + 145
                while time.monotonic() < deadline:
                    await asyncio.to_thread(controller.check_one)
                    row = (
                        (await client.get(route))
                        .raise_for_status()
                        .json()["attempts"][0]
                    )
                    if row["state"] in (
                        "failed",
                        "succeeded",
                        "cancelled",
                        "result_unconfirmed",
                    ):
                        assert row["state"] == "succeeded", (
                            row.get("diagnostic"),
                            row.get("first_error"),
                        )
                        return row
                    await asyncio.sleep(1)
                pytest.fail("PU job timed out")

            profile = (await post("profiles", {"target": "cpu", "name": "PU"}))[
                "revision"
            ]
            params = catalog.training_example(catalog.default_fit("pu"))
            params["output"]["bundle_uri"] = str(tmp_path / "pu-model")
            params["loss"]["class_prior"] = 1 / 3
            params["training"]["batch_size"] = 128
            run = await post(
                "runs",
                {
                    "request_key": uuid4().hex,
                    "algorithm": "pu",
                    "profile_revision": profile,
                    "workers": 2,
                    "cpus_per_worker": 1,
                    "config": params,
                    "sdk_inputs": {
                        "train": {
                            "ingestion": {
                                "engine": "tributo.ray_data",
                                "source": {"type": "parquet", "path": str(train)},
                            },
                            "features": ["f", "g"],
                            "label": "observed",
                        }
                    },
                },
            )
            fit = await wait("runs/" + run["id"])
            model = await post("models", {"run_id": run["id"], "attempt_id": fit["id"]})
            inp = model["input_signature"]["input_fields"][0]["name"]
            output = model["output_signature"]["output_fields"][0]["name"]
            result = await post(
                "predictions",
                {
                    "request_key": uuid4().hex,
                    "model_version": model["id"],
                    "profile_revision": profile,
                    "input_path": str(test),
                    "label_column": "observed",
                    "truth_column": "actual",
                    "evaluation_id": "row_id",
                    "input_binding": {
                        "tensors": [
                            {
                                "tensor_name": inp,
                                "columns": ["f", "g"],
                                "dtype": "float32",
                            }
                        ]
                    },
                    "output_binding": {
                        "tensors": [
                            {
                                "tensor_name": output,
                                "column": "score",
                                "semantic": "score",
                            }
                        ]
                    },
                },
            )
            row = await wait("predictions/" + result["id"])
            evaluation = row["result"]["evaluation"]
            assert (
                evaluation["evaluated"] == 1024 and evaluation["pu"]["observed"] == 0.25
            )
            assert evaluation["pu"]["independent_truth"]
            assert "AUC" in evaluation["metrics"] and "pu_auc" in evaluation["metrics"]
    finally:
        engine.dispose()


@pytest.mark.asyncio
@pytest.mark.timeout(490)
async def test_experiment_search_and_formal_fit(deployment, tmp_path):
    """Search alone produces parameters. Training applies them exactly once."""
    import secrets

    engine = postgres_engine(os.environ["TRIBUTO_TEST_PLATFORM_POSTGRES"])
    try:
        migrate(engine)
        store = PlatformStore(engine, deployment.project)
        token = secrets.token_urlsafe(24)
        app = create_app(token, store=store, deployment=deployment)
        inputs = {}
        for i, role in enumerate(["train", "validation"]):
            path = tmp_path / (role + ".parquet")
            pq.write_table(
                pa.table(
                    {
                        "signal": [x % 7 for x in range(160)],
                        "secondary": [x % 5 for x in range(160)],
                        "label": [int(x % 7 > 2 + i) for x in range(160)],
                    }
                ),
                path,
            )
            inputs[role] = {
                "ingestion": {
                    "engine": "tributo.ray_data",
                    "source": {"type": "parquet", "path": str(path)},
                },
                "features": ["signal", "secondary"],
                "label": "label",
            }
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost/api/platform/",
            headers={"Authorization": "Bearer " + token},
        ) as client:

            async def post(route, payload):
                r = await client.post(route, json=payload)
                assert r.is_success, (route, r.text)
                return r.json()

            profile = await post("profiles", {"target": "cpu", "name": "search"})
            run_ids = []
            for action in ["search", "fit"]:
                output = tmp_path / action / "bundle"
                params = {
                    "algorithm": "xgboost",
                    "workers": 1,
                    "cpus_per_worker": 1,
                    "profile_revision": profile["revision"],
                    "request_key": uuid4().hex,
                    "sdk_inputs": inputs,
                    "config": {
                        "model": {
                            "objective": "binary:logistic",
                            "eval_metric": ["logloss"],
                        },
                        "data": {"label_col": "label"},
                        "training": {"num_rounds": 2},
                        "output": {"bundle_uri": str(output)},
                        "ray": {"storage_path": str(tmp_path / action / "train")},
                    },
                    "search": {
                        "action": action,
                        "grid": {"model.max_depth": [2, 3]},
                        "metric": "validation-logloss",
                        "concurrency": 1,
                        "time_budget_s": 180,
                    },
                }
                if action == "search":
                    for field, values in (
                        ("training.num_rounds", [2, 0]),
                        ("training.unknown", [1]),
                        ("training.num_rounds", [1.5]),
                    ):
                        invalid = {
                            **params,
                            "search": {**params["search"], "grid": {field: values}},
                        }
                        assert (
                            await client.post("runs/validate", json=invalid)
                        ).status_code == 422
                await post("runs/validate", params)
                run = await post("runs", params)
                assert await post("runs", params) == run
                run_ids.append(run["id"])
                route = "runs/" + run["id"]
                stop = time.monotonic() + 215
                while time.monotonic() < stop:
                    controller = TrainingController(RunStore(store), deployment)
                    await asyncio.to_thread(controller.check_one)
                    current = (
                        (await client.get(route))
                        .raise_for_status()
                        .json()["attempts"][0]
                    )
                    if current["state"] in {
                        "succeeded",
                        "failed",
                        "cancelled",
                        "result_unconfirmed",
                    }:
                        break
                    await asyncio.sleep(1)
                assert current["state"] == "succeeded", (
                    current["diagnostic"],
                    current.get("first_error"),
                )
                receipt = current["receipt"]
                summary = receipt["tuning"]
                assert (summary["metric"], summary["mode"]) == (
                    "validation-logloss",
                    "min",
                )
                assert len(summary["trials"]) == 2
                assert summary["objective_value"] == min(
                    t["score"] for t in summary["trials"]
                )
                print(
                    action,
                    summary["metric"],
                    summary["mode"],
                    summary["parameters"],
                    flush=True,
                )
                import json

                draft = (await client.get(route + "/draft")).raise_for_status().json()
                assert (
                    json.loads(draft["configuration_json"])["model"]["max_depth"]
                    == summary["parameters"]["model.max_depth"]
                )
                model = {"run_id": run["id"], "attempt_id": current["id"]}
                if action == "search":
                    assert not receipt["bundle"] and not output.exists()
                    assert (await client.post("models", json=model)).status_code == 422
                else:
                    assert receipt["bundle"] and output.is_dir()
                    a = await post("models", model)
                    assert a["id"] == (await post("models", model))["id"]
            group = await post(
                "runs/experiments",
                {"name": "Recovery", "tags": ["cpu"], "runs": run_ids},
            )
            assert group["runs"] == run_ids
    finally:
        engine.dispose()
