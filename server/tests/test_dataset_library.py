"""Studio logical datasets. No worker, training jobs, or network required."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
import pytest
import pytest_asyncio
import sqlalchemy as sa
from tributo_server import catalog
from tributo_server.app import create_app
from tributo_server.local import local_deployment
from tributo_server.model_api import versions
from tributo_server.platform_store import PlatformStore, database_engine, migrate
from tributo_server.run_store import RunStore, attempts
from tributo_server.tributo_platform_worker.prediction import (
    Fragment,
    PredictionExecution,
    PredictionManifest,
    PredictionReceipt,
)
from tributo_server.tributo_platform_worker.training import TrainingExecution

ROOT = "/api/platform"
LIB = ROOT + "/dataset-library"


@pytest_asyncio.fixture
async def workspace(tmp_path, monkeypatch):
    table = pa.table(
        {
            "row_id": range(140),
            "a": range(140),
            "b": [1.5, None] * 70,
            "label": [1, 0] * 70,
            "group": ["red", "blue"] * 70,
        }
    )
    pq.write_table(table, tmp_path / "input.parquet")
    csv.write_csv(table, tmp_path / "input.csv")
    engine = database_engine(
        sa.URL.create("sqlite", database=str(tmp_path / "studio.db"))
    )
    try:
        migrate(engine)
        store = PlatformStore(engine, "local")
        deployment = local_deployment(tmp_path)
        source = store.save(
            "connection",
            {
                "name": "Disk",
                "settings": {"kind": "local", "root": str(tmp_path), "name": "Disk"},
            },
        )
        target = deployment.clusters["local"]
        profile = store.save(
            "profile",
            {
                "target": "local",
                "name": "CPU",
                "instance": target.instance,
                "environment": target.environment,
                "kind": "local",
            },
        )
        definition = {
            "name": "Forest",
            "connection": {
                "revision": str(source["revision"]),
                "resource": "input.parquet",
            },
            "columns": ["a", "b", "row_id", "label", "group"],
            "features": ["a", "b"],
            "identity": "row_id",
            "label": "label",
            "steps": [
                {"op": "gte", "columns": ["a"], "value": "5"},
                {"op": "fill", "columns": ["b"], "value": "0"},
            ],
        }
        app = create_app("", local_preview=True, store=store, deployment=deployment)
        for module in ("training_api", "prediction_api"):
            monkeypatch.setattr(
                "tributo_server." + module + ".ProbeClient",
                lambda _: SimpleNamespace(cluster_id=lambda: "isolated"),
            )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            yield client, store, definition, str(profile["revision"]), source
    finally:
        engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("format", ["parquet", "csv"])
async def test_preview_and_revisions(workspace, format):
    client, store, plan, _, source = workspace
    plan["connection"].update(format=format, resource="input." + format)
    fields = (
        (await client.post(LIB + "/schema", json=plan["connection"]))
        .raise_for_status()
        .json()
    )
    assert [field["name"] for field in fields["columns"]] == [
        "row_id",
        "a",
        "b",
        "label",
        "group",
    ]
    plan["steps"] = [
        {"op": "between", "columns": ["a"], "value": "3", "upper": "20"},
        {"op": "in", "columns": ["group"], "value": "red, blue"},
        {"op": "not_null", "columns": ["b"]},
        {"op": "lt", "columns": ["a"], "value": "0", "enabled": False},
        {"op": "cast", "columns": ["a"], "value": "float64"},
        {"op": "rename", "columns": ["a"], "value": "new_a"},
        {"op": "drop", "columns": ["group"]},
        {"op": "select", "columns": ["b", "new_a", "row_id", "label"]},
        {"op": "limit", "value": "4"},
        {"op": "StandardScaler", "columns": ["new_a"]},
    ]
    plan["features"] = ["new_a", "b"]
    sample = (await client.post(LIB + "/preview", json=plan)).raise_for_status().json()
    assert len(sample["before"]["rows"]) == 100
    assert sample["before"]["stats"][1]["missing"] == 50
    assert len(sample["after"]["rows"]) == 4
    assert [r[2] for r in sample["after"]["rows"]] == [4, 6, 8, 10]
    assert sum(r[1] for r in sample["after"]["rows"]) == pytest.approx(0)
    assert sum(b["count"] for b in sample["after"]["stats"][1]["distribution"]) == 4
    first = (await client.post(LIB, json=plan)).raise_for_status().json()
    assert "before" not in first and "after" not in first
    assert first["location"] == str(
        Path(source["settings"]["root"]) / ("input." + format)
    )
    assert first["preprocessing"]["steps"][0]["name"] == "StandardScaler"
    assert (
        await client.delete(ROOT + "/connections/" + str(source["id"]))
    ).status_code == 409
    plan["name"] = "Renamed"
    update = LIB + "?base=" + first["revision"]
    second = (await client.post(update, json=plan)).raise_for_status().json()
    assert (await client.post(update, json=plan)).status_code == 409
    assert (await client.get(LIB)).json() == [second]
    history = (await client.get(LIB + "/" + first["revision"])).json()["history"]
    assert [item["version"] for item in history] == [2, 1]
    assert history[1]["definition"]["name"] == "Forest"
    assert (await client.delete(LIB + "/" + first["revision"])).status_code == 409
    assert (await client.delete(LIB + "/" + second["revision"])).is_success
    assert (await client.get(LIB)).json() == []
    assert (await client.get(LIB + "/" + first["revision"])).json()["removed"]
    assert not PlatformStore(store.engine, "other").list("dataset_plan")


@pytest.mark.asyncio
async def test_bad_inputs_and_scope(workspace, tmp_path):
    client, store, plan, _, _ = workspace
    for invalid in (
        {"columns": ["a", "a"]},
        {"features": ["label"]},
        {"features": ["absent"]},
        {"steps": [{"op": "python"}]},
        {"steps": [{"op": "eq", "columns": ["a"], "value": "invalid"}]},
        {"steps": [{"op": "drop", "columns": ["label"]}]},
        {"steps": [{"op": "StandardScaler", "columns": ["label"]}]},
        {
            "steps": [
                {"op": "StandardScaler", "columns": ["b"]},
                {"op": "limit", "value": "1"},
            ]
        },
        {"connection": {**plan["connection"], "resource": "../input.parquet"}},
        {"connection": {**plan["connection"], "snapshot_id": "777"}},
    ):
        assert (await client.post(LIB, json={**plan, **invalid})).status_code == 422
    token = uuid4().hex
    app = create_app(token, store=store, deployment=local_deployment(tmp_path))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as secured:
        response = await secured.post(
            LIB + "/schema",
            json=plan["connection"],
            headers={"Authorization": "Bearer " + token},
        )
        assert response.status_code == 403
    assert (await client.get(LIB)).json() == []


def legacy_dataset(store, settings, resource, **extra):
    connection = store.save("connection", {"name": "Original", "settings": settings})
    revision = store.save(
        "dataset_plan",
        {
            "name": settings["kind"],
            "source_name": "Original",
            "kind": settings["kind"],
            "version": 1,
            "updated_at": datetime.now(UTC).isoformat(),
            "definition": {
                "connection": {
                    "revision": str(connection["revision"]),
                    "resource": resource,
                    **extra,
                }
            },
        },
    )
    return connection, str(revision["revision"])


@pytest.mark.asyncio
async def test_connection_usage_tracks_only_active_direct_dataset_versions(workspace):
    client, store, plan, _, source = workspace
    first = (await client.post(LIB, json=plan)).raise_for_status().json()
    update = (
        (
            await client.post(
                LIB + "?base=" + first["revision"], json={**plan, "name": "Latest"}
            )
        )
        .raise_for_status()
        .json()
    )
    conn = ROOT + "/connections"

    async def listing():
        rows = (
            (await client.get(conn + "?include_datasets=true"))
            .raise_for_status()
            .json()["items"]
        )
        return {row["id"]: row for row in rows}

    original = str(source["id"])
    assert "datasets" not in (await client.get(conn)).json()["items"][0]
    row = (await listing())[original]
    assert row["datasets"] == [
        {
            "name": "Latest",
            "version": 2,
            "revision": update["revision"],
            "previous": False,
        }
    ]
    # Editing a connection must not reassign its datasets to a different connection with the old name.
    (
        await client.put(
            conn + "/" + original, json={**source["settings"], "name": "Renamed"}
        )
    ).raise_for_status()
    other = (await client.post(conn, json=source["settings"])).raise_for_status().json()
    rows = await listing()
    assert rows[other["id"]]["datasets"] == []
    assert rows[original]["name"] == "Renamed"
    assert rows[original]["datasets"] == [{**row["datasets"][0], "previous": True}]
    plan["connection"]["revision"] = other["revision"]
    moved = (
        (await client.post(LIB + "?base=" + update["revision"], json=plan))
        .raise_for_status()
        .json()
    )
    rows = await listing()
    assert rows[original]["datasets"] == []
    assert [d["revision"] for d in rows[other["id"]]["datasets"]] == [moved["revision"]]
    (await client.delete(LIB + "/" + moved["revision"])).raise_for_status()
    assert (await listing())[other["id"]]["datasets"] == []


@pytest.mark.asyncio
async def test_connection_locations_and_pinned_iceberg_storage(workspace):
    client, store, _, _, _ = workspace
    storage, key = legacy_dataset(
        store, {"kind": "s3", "bucket": "forest", "prefix": "raw"}, "train.parquet"
    )
    lake, lake_key = legacy_dataset(
        store,
        {
            "kind": "iceberg",
            "catalog": "studio",
            "uri": "http://catalog/iceberg",
            "storage_revision": str(storage["revision"]),
        },
        "studio.train",
    )
    store.save(
        "connection",
        {"name": "New bucket", "settings": {"kind": "s3", "bucket": "replacement"}},
        entity=storage["id"],
    )
    db, _ = legacy_dataset(
        store, {"kind": "clickhouse", "host": "::1", "database": "studio"}, "train"
    )
    managed = store.save(
        "source",
        {
            "name": "Managed",
            "target": "warehouse",
            "target_config": {
                "dialect": "doris",
                "host": "doris",
                "port": 19030,
                "database": "studio",
                "http_port": 18030,
                "metadata_ref": "META",
                "worker_ref": "WORKER",
            },
        },
    )
    response = (
        await client.get(ROOT + "/connections?include_datasets=true")
    ).raise_for_status()
    rows = {row["id"]: row for row in response.json()["items"]}
    assert rows[str(db["id"])]["display_location"] == "[::1]:8123/studio"
    assert rows[str(db["id"])]["location"] == "[::1]:8123"
    assert rows[str(managed["id"])]["display_location"] == "doris:19030/studio"
    assert rows[str(managed["id"])]["settings"]["http_port"] == 18030
    assert "metadata_ref" not in response.text and "worker_ref" not in response.text
    bucket = rows[str(storage["id"])]
    assert bucket["display_location"] == "s3://replacement"
    assert [ds["revision"] for ds in bucket["datasets"]] == [key]
    catalog = rows[str(lake["id"])]
    assert [ds["revision"] for ds in catalog["datasets"]] == [lake_key]
    assert catalog["display_location"] == "http://catalog/iceberg"
    assert catalog["storage"] == {
        "name": "Original",
        "location": "s3://forest/raw",
        "previous": True,
    }


@pytest.mark.asyncio
async def test_location_uses_original_connection_without_opening_sources(
    workspace, monkeypatch
):
    client, store, _, _, _ = workspace

    def unexpected(*args, **kwargs):
        pytest.fail("Opening a dataset from the library must not scan external data")

    monkeypatch.setattr("tributo_server.dataset_library.read_sample", unexpected)
    rows = [
        (
            {
                "kind": "doris",
                "host": "localhost",
                "port": 19030,
                "database": "studio",
                "credential_ref": "DORIS_READER",
            },
            "train",
            "localhost:19030/studio.train",
        ),
        (
            {"kind": "clickhouse", "host": "::1", "database": "events"},
            "visits",
            "[::1]:8123/events.visits",
        ),
        (
            {
                "kind": "postgresql",
                "host": "pg",
                "database": "shop",
                "database_schema": "sales",
            },
            "orders",
            "pg:5432/shop.sales.orders",
        ),
        (
            {"kind": "postgresql", "host": "pg", "database": "shop"},
            "orders",
            "pg:5432/shop.public.orders",
        ),
        (
            {
                "kind": "s3",
                "bucket": "demo",
                "prefix": "data/",
                "storage_profile": "PRIVATE_PROFILE",
            },
            "parquet/train.parquet",
            "s3://demo/data/parquet/train.parquet",
        ),
        (
            {"kind": "hdfs", "uri": "hdfs://namenode:8020/warehouse/"},
            "batch/in.csv",
            "hdfs://namenode:8020/warehouse/batch/in.csv",
        ),
        ({"kind": "local", "root": "/"}, "examples/sample.csv", "/examples/sample.csv"),
    ]
    expected = {}
    for settings, resource, address in rows:
        conn, key = legacy_dataset(store, settings, resource)
        expected[key] = address
        store.save(
            "connection",
            {"name": "Replacement", "settings": {"kind": "local", "root": "/other"}},
            entity=conn["id"],
        )
    response = (await client.get(LIB)).raise_for_status()
    assert {r["revision"]: r["location"] for r in response.json()} == expected
    assert (
        "DORIS_READER" not in response.text and "PRIVATE_PROFILE" not in response.text
    )
    for key, address in expected.items():
        response = (await client.get(f"{LIB}/{key}")).raise_for_status()
        assert response.json()["location"] == address


@pytest.mark.asyncio
async def test_iceberg_metadata_is_lazy_and_uses_pinned_snapshot(
    workspace, monkeypatch
):
    client, store, _, _, _ = workspace
    snapshot = "5531378077696460688"
    uri = "http://localhost:19001/iceberg"
    settings = {"kind": "iceberg", "catalog": "studio", "uri": uri}
    _, key = legacy_dataset(store, settings, "studio.train", snapshot_id=snapshot)
    _, live = legacy_dataset(store, settings, "studio.train")
    lookups = []
    handle = SimpleNamespace(
        location=lambda: "s3://demo/warehouse/table-123",
        current_snapshot=lambda: SimpleNamespace(snapshot_id=987),
        snapshot_by_id=lambda value: (
            SimpleNamespace(snapshot_id=value) if str(value) == snapshot else None
        ),
    )

    def catalog_for(request):
        lookups.append(request.source.catalog)
        return SimpleNamespace(load_table=lambda _: handle)

    monkeypatch.setattr("tributo_server.dataset_preview._catalog", catalog_for)
    listed = (await client.get(LIB)).raise_for_status().json()
    assert all(row["location"] == "studio.studio.train" for row in listed)
    detail = (await client.get(f"{LIB}/{key}")).raise_for_status().json()
    assert detail["catalog_uri"] == uri and not lookups
    result = (await client.get(f"{LIB}/{key}/iceberg")).raise_for_status().json()
    assert result == {
        "storage_location": "s3://demo/warehouse/table-123",
        "snapshot": snapshot,
    }
    assert lookups == ["studio"]
    assert (await client.get(f"{LIB}/{live}/iceberg")).json()["snapshot"] == "987"
    for bad in (
        "s3://user@demo/table",
        "s3://demo/key?X-Amz-Signature=private",
        "s3://demo/token%3Dprivate",
    ):
        handle.location = lambda value=bad: value
        result = (await client.get(f"{LIB}/{key}/iceberg")).raise_for_status()
        assert result.json()["storage_location"] is None
        assert "private" not in result.text

    def unavailable(_):
        raise OSError("sensitive catalog details")

    monkeypatch.setattr("tributo_server.dataset_preview._catalog", unavailable)
    error = await client.get(f"{LIB}/{key}/iceberg")
    assert error.status_code == 422 and "sensitive" not in error.text
    assert (await client.get(f"{LIB}/{key}")).json()[
        "location"
    ] == "studio.studio.train"


def training(profile, revision, algorithm="kmeans"):
    registration = catalog.default_fit(algorithm)
    spec = catalog.training_spec(registration)
    return {
        "request_key": "request",
        "profile_revision": profile,
        "algorithm": algorithm,
        "workers": spec.min_workers,
        "cpus_per_worker": spec.min_cpus,
        "config": catalog.training_example(registration),
        "sdk_inputs": {"train": {"dataset_revision": revision, "features": ["a", "b"]}},
    }


def prediction(store, profile, revision, attempt, *, fitted=None, preprocessing=None):
    version = uuid4()
    details = {
        "algorithm": "kmeans",
        "flavor": "onnx-runtime-v1",
        "batch_supported": True,
        "bundle": {
            "canonical_uri": "/tmp/fixture",
            "bundle_id": "fixture",
            "manifest_sha256": "a" * 64,
        },
        "input_signature": {
            "input_fields": [
                {"name": "features", "dtype": "float32", "shape": ["N", 2]}
            ]
        },
        "output_signature": {
            "output_fields": [{"name": "distance", "dtype": "float32", "shape": ["N"]}]
        },
        "dataset": {"features": ["a", "b"], "preprocessing": preprocessing},
        "fitted": fitted,
    }
    with store.engine.begin() as db:
        db.execute(
            versions.insert().values(
                project=store.project,
                id=version,
                attempt_id=attempt,
                details=details,
                created_at=datetime.now(UTC),
            )
        )
    return {
        "model_version": str(version),
        "profile_revision": profile,
        "request_key": "prediction",
        "dataset_revision": revision,
        "input_binding": {
            "tensors": [{"tensor_name": "features", "columns": ["a", "b"]}],
            "passthrough_columns": ["row_id"],
        },
        "output_binding": {
            "tensors": [
                {"tensor_name": "distance", "column": "distance", "semantic": "tensor"}
            ]
        },
    }


@pytest.mark.asyncio
async def test_export_isolates_iterative_checkpoints(workspace, tmp_path):
    client, store, plan, profile, _ = workspace
    saved = (await client.post(LIB, json=plan)).raise_for_status().json()
    body = training(profile, saved["revision"], "logistic_regression")
    config = body["config"]
    checkpoint = str(tmp_path / "checkpoints")
    config["runtime"] = {"checkpoint_dir": checkpoint + "/"}
    body["sdk_inputs"]["train"]["label"] = "label"
    run = UUID(
        (await client.post(ROOT + "/runs", json=body)).raise_for_status().json()["id"]
    )
    history = RunStore(store)
    [attempt] = history.read(run)[1]
    url = f"{ROOT}/runs/{run}/attempts/{attempt['id']}/configuration.json"

    async def exported_checkpoint():
        exported = (await client.get(url)).raise_for_status().json()
        return exported["algorithm_config"]["runtime"]["checkpoint_dir"]

    first, second = await exported_checkpoint(), await exported_checkpoint()
    assert first != second
    assert all(path.startswith(checkpoint + "-copy-") for path in (first, second))
    assert history.read(run)[1][0]["execution"]["config"] == config


@pytest.mark.asyncio
async def test_train_and_inference_share_pinned_dataset(workspace, tmp_path):
    client, store, plan, profile, _ = workspace
    plan["steps"].append({"op": "Normalizer", "columns": ["a", "b"], "value": "l2"})
    saved = (await client.post(LIB, json=plan)).raise_for_status().json()
    revision = saved["revision"]
    body = training(profile, revision)
    assert (await client.post(ROOT + "/runs/validate", json=body)).json() == {
        "valid": True
    }
    response = await client.post(ROOT + "/runs", json=body)
    run = UUID(response.raise_for_status().json()["id"])
    execution = TrainingExecution.model_validate(
        RunStore(store).read(run)[1][0]["execution"]
    )
    assert str(execution.dataset_revisions["train"]) == revision
    config = execution.sdk_config()
    assert config.preprocessing == saved["preprocessing"]
    assert config.preprocessing["steps"][0]["name"] == "Normalizer"
    assert config.inputs["train"].ingestion.transforms.steps[0].value == 5
    assert config.inputs["train"].ingestion.source.columns == plan["columns"]
    body["sdk_inputs"]["train"]["features"].reverse()
    assert (await client.post(ROOT + "/runs/validate", json=body)).status_code == 422
    fitted = {
        "raw": ["a", "b"],
        "output": ["a", "b"],
        "digest": "b" * 64,
        "requires_trust": False,
    }
    predict = prediction(
        store,
        profile,
        revision,
        execution.attempt_id,
        fitted=fitted,
        preprocessing=saved["preprocessing"],
    )
    for change in (
        {"input_path": "/tmp/test.parquet"},
        {"label_column": "a"},
        {
            "trust_preprocessing": True,
            "preprocessing": {"mode": "raw", "raw_columns": ["a"]},
        },
    ):
        assert (
            await client.post(
                ROOT + "/predictions/validate", json={**predict, **change}
            )
        ).status_code == 422
    assert (await client.post(ROOT + "/predictions/validate", json=predict)).json() == {
        "valid": True
    }
    response = await client.post(ROOT + "/predictions", json=predict)
    inference = UUID(response.raise_for_status().json()["id"])
    raw = RunStore(store, kind="prediction").read(inference)[1][0]["execution"]
    request = PredictionExecution.model_validate(raw).request
    assert request.preprocessing.raw_columns == ("a", "b")
    assert request.preprocessing.state_sha256 == "b" * 64
    assert not request.model.unsafe
    assert request.input.transforms.steps[1].type == "fill_null"
    related = (await client.get(LIB + "/" + revision)).json()["runs"]
    assert {item["id"] for item in related} == {str(run), str(inference)}
    pq.write_table(
        pa.table(
            {"a": ["x"], "b": [1.0], "row_id": [1], "group": ["red"], "label": [1]}
        ),
        tmp_path / "input.parquet",
    )
    assert (
        await client.post(ROOT + "/predictions/validate", json=predict)
    ).status_code == 422


@pytest.mark.asyncio
async def test_version_guards_and_feature_types(workspace):
    client, _, plan, profile, _ = workspace
    saved = (await client.post(LIB, json=plan)).raise_for_status().json()
    first = saved["revision"]
    body = training(profile, first)
    for columns in (["a", "group"], ["a", "label"], ["a", "missing"], ["a", "a"]):
        body["sdk_inputs"]["train"]["features"] = columns
        assert (
            await client.post(ROOT + "/runs/validate", json=body)
        ).status_code == 422
    plan["features"] = ["a", "group"]
    plan["steps"].append({"op": "OneHotEncoder", "columns": ["group"]})
    second = (
        (await client.post(LIB + "?base=" + first, json=plan)).raise_for_status().json()
    )
    body = training(profile, second["revision"])
    body["sdk_inputs"]["train"]["features"] = plan["features"]
    body["config"]["feature_count"] = 2
    response = await client.post(ROOT + "/runs/validate", json=body)
    assert response.status_code == 422
    assert "One-hot" in response.json()["detail"]
    assert (
        await client.post(ROOT + "/runs/validate", json=training(profile, first))
    ).is_success
    assert (await client.delete(LIB + "/" + second["revision"])).is_success
    assert (
        await client.post(ROOT + "/runs/validate", json=training(profile, first))
    ).status_code == 404


def test_executable_fitted_state_requires_pinned_local_consent():
    from tributo_server.prediction_api import dataset_binding
    from tributo_server.tributo_platform_worker.contracts import PlatformError

    row = {
        "definition": {},
        "schema": [{"name": "a", "type": "float"}],
        "preprocessing": None,
    }
    details = {
        "flavor": "onnx-runtime-v1",
        "input_signature": {"input_fields": []},
        "fitted": {
            "requires_trust": True,
            "digest": "c" * 64,
            "raw": ["a"],
            "output": ["scaled"],
        },
        "dataset": {
            "features": ["a"],
            "preprocessing": {"steps": [{"name": "StandardScaler"}]},
        },
    }
    binding = SimpleNamespace(
        passthrough_columns=(),
        tensors=[SimpleNamespace(columns=["scaled"], tensor_name="features")],
    )
    version = uuid4()
    for local, trust, model in (
        (False, True, version),
        (True, False, version),
        (True, True, None),
        (True, True, version),
    ):
        body = SimpleNamespace(
            label_column=None,
            preprocessing=None,
            trust_preprocessing=trust,
            model_version=model,
        )
        if local and trust and model:
            _, spec, allowed = dataset_binding(body, details, row, binding, local=local)
            assert (
                allowed and spec.raw_columns == ("a",) and spec.state_sha256 == "c" * 64
            )
        else:
            with pytest.raises(PlatformError, match="explicitly trust"):
                dataset_binding(body, details, row, binding, local=local)


@pytest.mark.asyncio
async def test_partition_directory_and_empty_sample(workspace, tmp_path):
    client, _, plan, _, _ = workspace
    directory = tmp_path / "records"
    directory.mkdir()
    table = pq.read_table(tmp_path / "input.parquet").slice(0, 0)
    pq.write_table(table, directory / "part-0.parquet")
    plan["connection"]["resource"] = "records"
    response = await client.post(LIB + "/preview", json=plan)
    result = response.raise_for_status().json()
    assert result["after"]["rows"] == []
    assert len(result["after"]["schema"]) == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["failed", "cancelled"])
async def test_prediction_retry_after_local_restart(
    workspace, tmp_path, monkeypatch, state
):
    client, store, plan, profile, _ = workspace
    dataset = (await client.post(LIB, json=plan)).raise_for_status().json()
    run = (
        (await client.post(ROOT + "/runs", json=training(profile, dataset["revision"])))
        .raise_for_status()
        .json()
    )
    attempt = RunStore(store).read(UUID(run["id"]))[1][0]["id"]
    body = prediction(store, profile, dataset["revision"], attempt)
    result = (
        (await client.post(ROOT + "/predictions", json=body)).raise_for_status().json()
    )
    run_id = UUID(result["id"])
    path = ROOT + "/predictions/" + result["id"] + "/retry"
    with store.engine.begin() as db:
        db.execute(
            attempts.update().where(attempts.c.run_id == run_id).values(state=state)
        )
    monkeypatch.setattr(
        "tributo_server.prediction_api.ProbeClient",
        lambda _: SimpleNamespace(cluster_id=lambda: "new-instance"),
    )
    assert (await client.post(path)).status_code == 409
    monkeypatch.setattr(
        "tributo_server.prediction_api._check_local_dependencies", lambda _: None
    )
    restarted = create_app(
        "",
        local_preview=True,
        store=store,
        deployment=local_deployment(tmp_path),
        start_runtime=lambda: None,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=restarted), base_url="http://localhost"
    ) as local:
        assert (await local.post(path)).status_code == 202
    history = RunStore(store, kind="prediction").read(run_id)[1]
    assert [row["execution"]["cluster_id"] for row in history] == [
        "new-instance",
        "isolated",
    ]
    assert history[0]["execution"]["model_version"] == body["model_version"]


@pytest.mark.asyncio
async def test_prediction_summary_and_bounded_output_preview(workspace):
    client, store, plan, profile, _ = workspace
    dataset = (await client.post(LIB, json=plan)).raise_for_status().json()
    run = (
        (await client.post(ROOT + "/runs", json=training(profile, dataset["revision"])))
        .raise_for_status()
        .json()
    )
    attempt = RunStore(store).read(UUID(run["id"]))[1][0]["id"]
    body = prediction(store, profile, dataset["revision"], attempt)
    result = (
        (await client.post(ROOT + "/predictions", json=body)).raise_for_status().json()
    )
    run_id = UUID(result["id"])
    row = RunStore(store, kind="prediction").read(run_id)[1][0]
    execution = PredictionExecution.model_validate(row["execution"])
    detail = ROOT + "/predictions/" + result["id"]
    preview = detail + "/attempts/" + str(row["id"]) + "/preview"
    assert (await client.get(preview)).status_code == 404
    folder = execution.output
    folder.mkdir(parents=True)
    part = folder / (uuid4().hex + ".parquet")
    pq.write_table(
        pa.table({"distance": list(range(25)), "row_id": list(range(25))}), part
    )
    manifest = PredictionManifest(
        fragments=(
            Fragment(
                name=part.name, sha256=hashlib.sha256(part.read_bytes()).hexdigest()
            ),
        ),
        rows=25,
    )
    raw = manifest.model_dump_json().encode()
    (folder / "fragments.json").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    receipt = PredictionReceipt(
        run_id=run_id,
        attempt_id=row["id"],
        submission_id=execution.submission_id,
        request_digest=execution.request_digest,
        model_version=execution.model_version,
        bundle_id=execution.bundle_id,
        manifest_sha256=execution.model_digest,
        status="succeeded",
        fragments_sha256=digest,
        sink={
            "sink_id": "parquet-v1",
            "result_id": digest,
            "uri": str(folder),
            "rows_written": 25,
        },
        evaluation={"seconds": 2, "throughput": 12.5},
    )
    with store.engine.begin() as db:
        db.execute(
            attempts.update()
            .where(attempts.c.id == row["id"])
            .values(state="succeeded", receipt=receipt.model_dump(mode="json"))
        )
    summary = (
        (await client.get(ROOT + "/analytics/predictions?days=7"))
        .raise_for_status()
        .json()
    )
    assert (
        summary["totals"]["rows"] == 25 and summary["totals"]["processing_seconds"] == 2
    )
    assert (
        summary["totals"]["total"] == 1
        and sum(d.get("rows", 0) for d in summary["days"]) == 25
    )
    summary = (await client.get(ROOT + "/predictions")).raise_for_status().json()[0]
    assert summary["dataset_name"] == "Forest · v1" and summary["throughput"] == 12.5
    assert summary["rows"] == 25 and summary["algorithm"] == "kmeans"
    payload = (await client.get(detail)).raise_for_status().json()
    assert (
        "trust_preprocessing" not in payload["configuration"]
        and "request_key" not in payload["configuration"]
    )
    assert payload["attempts"][0]["result"]["rows"] == 25
    sample = (await client.get(preview)).raise_for_status().json()
    assert sample == {"columns": ["distance"], "rows": [[i] for i in range(20)]}
    url = preview.removesuffix("preview") + "export"
    assert (await client.get(url + "?format=csv&column=secret")).status_code == 422
    csv_result = (await client.get(url + "?format=csv")).raise_for_status()
    assert csv_result.text.splitlines() == ["distance", *map(str, range(25))]
    binary = (
        await client.get(url + "?format=parquet&column=row_id&column=distance")
    ).raise_for_status()
    projected = pq.read_table(pa.BufferReader(binary.content))
    assert projected.column_names == ["row_id", "distance"]
    assert projected["row_id"].to_pylist() == list(range(25))
    part.write_bytes(b"changed")
    assert (await client.get(preview)).status_code == 422
    assert (await client.get(url + "?format=parquet")).status_code == 422


@pytest.mark.asyncio
async def test_browse_local_directory(workspace, tmp_path):
    client, _, plan, _, _ = workspace
    chosen = plan["connection"]
    result = await client.post(LIB + "/resources", json=chosen)
    assert result.raise_for_status().json()["tables"] == ["input.csv", "input.parquet"]
    assert (
        await client.post(LIB + "/resources?namespace=..", json=chosen)
    ).status_code == 422
    (tmp_path / "escaped").symlink_to(tmp_path.parent)
    assert (
        await client.post(
            LIB + "/schema", json={**chosen, "resource": "escaped/out.csv"}
        )
    ).status_code == 422
    assert (
        await client.post(LIB + "/resources?namespace=escaped", json=chosen)
    ).status_code == 422


def test_split_binding_is_reproducible_and_rejects_duplicate_ids():
    from tributo_server.dataset_split import SplitSpec, allocate
    from tributo_server.tributo_platform_worker.contracts import PlatformError

    table = pa.table({"key": range(240), "y": [i % 2 for i in range(240)]})

    def assigned(batches):
        return {
            k: role
            for role, sub in allocate(iter(batches), "key", SplitSpec())
            for k in sub["key"].to_pylist()
        }

    keys = assigned([table])
    assert set(keys.values()) == {"train", "validation", "test"}
    assert keys == assigned([table.slice(56), table.slice(0, 56)])
    assert set(keys) == set(range(240))
    with pytest.raises(PlatformError, match="Duplicate"):
        assigned([table, table.slice(0, 1)])
    with pytest.raises(ValueError, match="100"):
        SplitSpec(train=90)


def test_csv_protects_headers_without_renaming_parquet_columns(tmp_path):
    from csv import reader

    from tributo_server.data_export import _download

    columns = ["=1+2", " +score", "-name", "@field", "plain"]
    path = tmp_path / (uuid4().hex + ".parquet")
    pq.write_table(pa.table({column: [column] for column in columns}), path)
    fragment = Fragment(
        name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )
    parts = [(lambda name: (tmp_path / name).open("rb"), fragment)]
    with _download(parts, columns, 1, "csv") as output:
        rows = list(reader(output.read().decode().splitlines()))
    protected = ["'=1+2", "' +score", "'-name", "'@field", "plain"]
    assert rows == [protected, protected]
    with _download(parts, columns, 1, "parquet") as output:
        assert pq.ParquetFile(output).schema_arrow.names == columns


def test_split_without_id_and_csv_formula():
    from tributo_server.data_export import _cell
    from tributo_server.dataset_split import SplitSpec, allocate

    groups = allocate(
        iter([pa.table({"x": [1, 2, 3]}), pa.table({"x": [4, 5]})]), None, SplitSpec()
    )
    assert sorted(
        k for _, sub in groups for k in sub["studio_row_id"].to_pylist()
    ) == list(range(5))
    assert _cell(" +1") == "' +1"
    assert _cell(-12) == -12
    assert _cell([1, 2]) == "[1, 2]"


@pytest_asyncio.fixture
async def saved_splits(workspace, tmp_path):
    from tributo_server.dataset_split import fingerprint

    client, store, plan, profile, _ = workspace
    original = (await client.post(LIB, json=plan)).raise_for_status().json()

    def split(role, family=None):
        folder = tmp_path / ("split-" + uuid4().hex) / role
        folder.mkdir(parents=True)
        pq.write_table(
            pq.read_table(tmp_path / "input.parquet"), folder / "data.parquet"
        )
        definition = {
            **plan,
            "connection": {
                **plan["connection"],
                "resource": str(folder.relative_to(tmp_path)),
            },
        }
        record = {
            k: v for k, v in original.items() if k not in {"id", "revision", "location"}
        }
        record.update(
            definition=definition,
            split={
                "id": family or str(uuid4()),
                "source": original["revision"],
                "role": role,
                **fingerprint(folder),
            },
        )
        return store.save("dataset_plan", record)

    return original, split


@pytest.mark.asyncio
async def test_direct_training_inputs_cannot_rebind_saved_split_files(
    workspace, saved_splits, tmp_path
):
    client, _, plan, profile, _ = workspace
    original, split = saved_splits
    body = training(profile, original["revision"])
    root = {**plan["connection"], "resource": "."}
    body["sdk_inputs"]["train"] = {"features": plan["features"], "connection": root}
    assert (await client.post(ROOT + "/runs/validate", json=body)).is_success
    connection = split("test")["definition"]["connection"]
    folder = tmp_path / connection["resource"]

    def direct(path):
        return {
            "ingestion": {
                "engine": "tributo.ray_data",
                "source": {"type": "parquet", "path": path},
            }
        }

    for source in (
        {"connection": connection},
        direct(str(folder / "data.parquet")),
        direct(folder.as_uri()),
        {"connection": root},
        direct(str(tmp_path)),
        direct(tmp_path.parent.as_uri()),
    ):
        body["sdk_inputs"]["train"] = {"features": plan["features"], **source}
        for route in ("/runs/validate", "/runs"):
            response = await client.post(ROOT + route, json=body)
            assert response.status_code == 422 and "split revision" in response.text
    body["sdk_inputs"]["train"] = {
        "features": plan["features"],
        "connection": plan["connection"],
    }
    assert (await client.post(ROOT + "/runs/validate", json=body)).is_success

    sibling = tmp_path / "ordinary"
    sibling.mkdir()
    (sibling / "data.parquet").write_bytes((tmp_path / "input.parquet").read_bytes())
    body["sdk_inputs"]["train"] = {"features": plan["features"], **direct(str(sibling))}
    assert (await client.post(ROOT + "/runs/validate", json=body)).is_success


@pytest.mark.asyncio
async def test_split_lineage_survives_rename_and_rejects_mixing(
    workspace, saved_splits, tmp_path
):
    client, _, _, profile, _ = workspace
    original, split = saved_splits
    train, validation, test = map(split, ("train", "validation", "test"))
    data = training(profile, str(train["revision"]))
    data["sdk_inputs"]["validation"] = {
        **data["sdk_inputs"]["train"],
        "dataset_revision": str(validation["revision"]),
    }
    response = await client.post(ROOT + "/runs/validate", json=data)
    assert response.status_code == 422 and "same split" in response.text
    paired = split("validation", train["split"]["id"])

    async def validate(left, right):
        request = {
            **data,
            "algorithm": "xgboost",
            "workers": 1,
            "cpus_per_worker": 1,
            "config": {
                "data": {"label_col": "label"},
                "training": {"num_rounds": 2},
                "output": {"bundle_uri": str(tmp_path / "model")},
                "ray": {"storage_path": str(tmp_path / "checkpoints")},
            },
            "sdk_inputs": {
                role: {
                    "features": ["a", "b"],
                    "label": "label",
                    "dataset_revision": str(item["revision"]),
                }
                for role, item in (("train", left), ("validation", right))
            },
        }
        return await client.post(ROOT + "/runs/validate", json=request)

    assert (await validate(train, paired)).is_success
    for left, right in ((original, paired), (train, original)):
        response = await validate(left, right)
        assert response.status_code == 422 and "source revision" in response.text
    renamed = {**test["definition"], "name": "renamed"}
    result = (
        (await client.post(LIB + "?base=" + str(test["revision"]), json=renamed))
        .raise_for_status()
        .json()
    )
    assert result["split"] == test["split"]
    assert (await client.post(LIB, json=renamed)).status_code == 422
    rejected = await client.post(
        ROOT + "/runs/validate", json=training(profile, result["revision"])
    )
    assert rejected.status_code == 422 and "assigned roles" in rejected.text
    (tmp_path / renamed["connection"]["resource"] / "extra.parquet").write_bytes(
        (tmp_path / "input.parquet").read_bytes()
    )
    assert (
        await client.post(
            ROOT + "/runs/validate", json=training(profile, result["revision"])
        )
    ).status_code == 409


def test_local_split_bounds_before_writing(monkeypatch):
    from tributo_server import dataset_split
    from tributo_server.tributo_platform_worker.contracts import PlatformError

    batch = pa.table({f"f{i}": [1] for i in range(128)})
    with pytest.raises(PlatformError, match="127 columns"):
        list(dataset_split._bounded([batch], None))
    assert list(dataset_split._bounded([batch], "f0")) == [batch]
    monkeypatch.setattr(dataset_split, "_MAX_BYTES", batch.nbytes)
    with pytest.raises(PlatformError, match="256 MiB"):
        list(dataset_split._bounded([batch, batch], "f0"))


@pytest.mark.asyncio
async def test_browse_sorted_page(workspace, tmp_path):
    client, _, plan, _, _ = workspace
    for index in reversed(range(257)):
        (tmp_path / f"file-{index:03}.csv").touch()
    data = (
        (await client.post(LIB + "/resources", json=plan["connection"]))
        .raise_for_status()
        .json()
    )
    assert data["truncated"] and data["tables"] == [
        f"file-{i:03}.csv" for i in range(256)
    ]
