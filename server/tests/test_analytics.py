"""Analytics over recorded metadata. No Ray runtime, filesystem model reads or jobs."""

import json
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import numpy as np
import pytest
import pytest_asyncio
import sqlalchemy as sa
from tributo_server.app import create_app
from tributo_server.local import local_deployment
from tributo_server.model_api import versions
from tributo_server.platform_store import PlatformStore, database_engine, migrate
from tributo_server.run_store import AttemptSpec, RunStore, attempts
from tributo_server.tributo_platform_worker.evaluation import binary, regression


@pytest_asyncio.fixture
async def analytics(tmp_path):
    engine = database_engine(
        sa.URL.create("sqlite", database=str(tmp_path / "stats.db"))
    )
    try:
        migrate(engine)
        store = PlatformStore(engine, "local")
        app = create_app(
            "", store=store, local_preview=True, deployment=local_deployment(tmp_path)
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost/api/platform/",
        ) as client:
            yield store, client
    finally:
        engine.dispose()


def record(store, execution, receipt=None, state="succeeded", monitor=None, run=None):
    kind = "prediction" if "model_version" in execution else "training"
    history = RunStore(store, kind=kind)
    spec = AttemptSpec(uuid4(), "job", execution)
    if run is None:
        run = uuid4()
        history.create(run, str(run), "b" * 64, {"kind": kind}, spec)
    else:
        history.retry(run, spec)
    with store.engine.begin() as db:
        db.execute(
            attempts.update()
            .where(attempts.c.id == spec.id)
            .values(state=state, receipt=receipt, monitor=monitor)
        )
    return run, spec.id


@pytest.mark.asyncio
async def test_project_experiments_pin_revisions_and_preserve_attempts(analytics):
    store, client = analytics
    run, attempt = record(store, {"algorithm": "logistic_regression"})
    other = PlatformStore(store.engine, "another")
    hidden, _ = record(other, {"algorithm": "xgboost"})
    route = "runs/experiments"
    body = {"name": "Retention", "tags": ["sample"], "runs": [str(run)]}
    invalid = await client.post(route, json={**body, "runs": [str(hidden)]})
    assert invalid.status_code == 404
    result = (await client.post(route, json=body)).raise_for_status().json()
    edited = {**body, "name": "Trial", "base": result["revision"]}
    changed = (await client.post(route, json=edited)).raise_for_status().json()
    assert changed["id"] == result["id"]
    assert (await client.post(route, json=edited)).status_code == 409
    assert (await client.get(route)).json() == [changed]
    assert RunStore(store).read(run)[1][0]["id"] == attempt


def test_threshold_sweep_groups_ties_and_keeps_ks_exact():
    report = binary(np.array([1, 0, 1, 0]), np.array([0.9, 0.6, 0.6, 0.1]))
    assert report["threshold_counts"][60] == [1, 1, 0, 2]
    assert report["threshold_counts"][61] == [2, 0, 1, 1]
    assert report["metrics"]["KS"] == 0.5
    assert report["lift"][1] == pytest.approx([0.75, 4 / 3])
    single = binary(np.array([0, 0]), np.array([0.2, 0.6]))
    assert "KS" not in single["metrics"] and "lift" not in single


@pytest.mark.asyncio
async def test_overview_sums_successful_predictions_across_algorithms(analytics):
    store, client = analytics
    for algorithm, state in [
        ("kmeans", "succeeded"),
        ("logistic_regression", "succeeded"),
        ("xgboost", "failed"),
    ]:
        record(
            store,
            {"model_version": str(uuid4()), "algorithm": algorithm},
            {"sink": {"rows_written": 100_000}},
            state=state,
        )
    days = (await client.get("overview")).raise_for_status().json()
    assert days[-1]["rows"] == 200_000
    assert days[-1]["prediction"]["succeeded"] == 2
    assert days[-2]["rows"] is None


@pytest.mark.asyncio
async def test_model_reports_effective_tuning_parameters(analytics):
    store, client = analytics
    config = {
        "model": {"max_depth": 3, "eta": 0.1},
        "output": {"bundle_uri": "/tmp/model"},
    }
    tuning = {"parameters": {"model.max_depth": 4}}
    run, attempt = record(
        store,
        {"algorithm": "xgboost", "config": config},
        {
            "status": "succeeded",
            "bundle": {"canonical_uri": "/tmp/model", "bundle_id": "m"},
            "tuning": tuning,
        },
    )
    asset = (await client.get("models/assets")).raise_for_status().json()["items"][0]
    detail = (await client.get(f"analytics/models/{attempt}")).raise_for_status().json()
    assert asset["model"] == {"max_depth": 4, "eta": 0.1}
    assert detail["parameters"] == {"model": asset["model"]}
    assert detail["tuning"] == tuning
    assert RunStore(store).read(run)[1][0]["execution"]["config"] == config


@pytest.mark.asyncio
async def test_completed_search_preserves_exact_parameters_in_both_views(analytics):
    store, client = analytics
    seeds = [9007199254740992, 9007199254740993]
    tuning = {
        "metric": "inertia",
        "mode": "min",
        "objective_value": 0.1,
        "parameters": {"seed": seeds[1]},
        "trials": [
            {
                "parameter": seed,
                "parameters": {"seed": seed},
                "score": score,
                "status": "completed",
            }
            for seed, score in zip(seeds, (0.2, 0.1), strict=True)
        ],
    }
    execution = {
        "algorithm": "kmeans",
        "config": {"seed": 1},
        "project": "local",
        "run_id": str(uuid4()),
        "attempt_id": str(uuid4()),
        "submission_id": "job",
        "request_digest": "a" * 64,
        "cluster_id": "local",
        "workers": 1,
        "cpus_per_worker": 1,
        "profile": {
            "id": str(uuid4()),
            "revision": str(uuid4()),
            "name": "CPU",
            "target": "cpu",
            "instance": "local",
            "environment": "cpu",
        },
        "search": {"action": "fit", "grid": {"seed": seeds}},
    }
    run, attempt = record(
        store,
        execution,
        {
            "status": "succeeded",
            "bundle": {"canonical_uri": "/tmp/model", "bundle_id": "m"},
            "tuning": tuning,
        },
    )
    detail = (await client.get(f"runs/{run}")).raise_for_status().json()
    model = (await client.get(f"analytics/models/{attempt}")).raise_for_status().json()
    for result in (detail["attempts"][0]["receipt"]["tuning"], model["tuning"]):
        assert json.loads(result["parameters_json"]) == {"seed": seeds[1]}
        assert [
            json.loads(t["parameters_json"])["seed"] for t in result["trials"]
        ] == seeds
        assert result["best_index"] == 1
    assert RunStore(store).read(run)[1][0]["receipt"]["tuning"] == tuning


def test_legacy_single_parameter_trials_mark_only_the_first_winning_score():
    from tributo_server.analytics import tuning_view

    view = tuning_view(
        {
            "parameters": {"seed": 7},
            "objective_value": 0.1,
            "trials": [
                {"parameter": 7, "score": score} for score in (None, 0.2, 0.1, 0.1)
            ],
        }
    )
    assert view["best_index"] == 2
    assert json.loads(view["trials"][2]["parameters_json"]) == {"seed": 7}


@pytest.mark.asyncio
async def test_uplift_history_distinguishes_covertype_and_legacy_criteo(analytics):
    store, client = analytics
    legacy = {"algorithm": "x_learner", "example": True}
    record(store, legacy, state="queued")
    record(store, {**legacy, "example_dataset": "Covertype"}, state="queued")
    history = (await client.get("runs")).raise_for_status().json()
    assert {item["dataset_name"] for item in history} == {"Covertype", "Criteo Uplift"}


@pytest.mark.asyncio
async def test_custom_uplift_ranking_requires_matching_treatment(analytics):
    from tributo_server.analytics import _history

    store, _ = analytics
    version = uuid4()
    execution = {
        "model_version": str(version),
        "algorithm": "x_learner",
        "dataset_revision": str(uuid4()),
        "request": {"input": {"source": {"snapshot_id": 123}}},
        "label_column": "purchase",
    }
    receipt = {
        "status": "succeeded",
        "model_version": str(version),
        "evaluation": {"evaluated": 10, "metrics": {"AUUC": 0.2, "Qini": 0.1}},
        "sink": {"rows_written": 10},
    }
    ids = [
        record(store, {**execution, "treatment_column": treatment}, receipt)[1]
        for treatment in ("coupon", "coupon", "sms", None)
    ]
    keys = {row["id"]: row["benchmark"] for row in _history(store, version)}
    coupon, repeat, sms, missing = (keys[id_] for id_ in ids)
    assert coupon and coupon == repeat
    assert sms and sms != coupon
    assert missing is None


@pytest.mark.asyncio
async def test_latest_attempt_and_all_deliveries(analytics):
    store, client = analytics
    dataset = store.save(
        "dataset_plan",
        {"name": "Forest", "version": 3, "schema": [{"name": "x", "type": "float"}]},
    )
    execution = {
        "algorithm": "dnn",
        "dataset_revisions": {"train": str(dataset["revision"])},
        "config": {},
        "sdk_inputs": {"train": {"features": ["x"]}},
    }
    receipt = {
        "status": "succeeded",
        "metrics": {"train_loss": [0.6, 0.3]},
        "bundle": {"canonical_uri": "s3://test/forest", "bundle_id": "forest"},
    }
    run, _ = record(store, execution, state="failed")
    _, success = record(
        store,
        execution,
        receipt,
        monitor={"started_ms": 1700000000000, "ended_ms": 1700000012000},
        run=run,
    )
    record(store, {"algorithm": "kmeans"}, state="failed")
    record(store, {"algorithm": "kmeans"}, state="queued")
    record(PlatformStore(store.engine, "outside"), execution, receipt)
    for days in (7, 30, 90):
        summary = (
            (await client.get(f"analytics/training?days={days}"))
            .raise_for_status()
            .json()
        )
        assert len(summary["days"]) == days
        assert summary["totals"] == {
            "total": 3,
            "succeeded": 1,
            "failed": 1,
            "active": 1,
            "timed": 1,
            "seconds": 12,
        }
    assert (await client.get("analytics/training?days=2")).status_code == 422
    assert (await client.get("analytics/models?timezone=Bad/Zone")).status_code == 422
    history = (await client.get("runs")).raise_for_status().json()
    row = next(r for r in history if r["id"] == str(run))
    assert row["attempt_id"] == str(success) and row["duration"] == 12
    assert row["dataset_name"] == "Forest · v3" and row["metrics"] == {
        "train_loss": 0.3
    }
    assert len((await client.get("runs?offset=1")).json()) == 2
    assets = (await client.get("models/assets")).raise_for_status().json()["items"]
    assert len(assets) == 1 and assets[0]["dataset_name"] == row["dataset_name"]
    summary = (await client.get("analytics/models")).raise_for_status().json()
    assert summary["totals"] == {"total": 1, "registered": 0, "batch": 0}
    assert (
        summary["storage"] == {"S3": 1}
        and sum(d.get("total", 0) for d in summary["days"]) == 1
    )
    details = (
        (await client.get(f"analytics/models/{success}")).raise_for_status().json()
    )
    assert (
        details["features"] == [{"name": "x", "type": "float"}]
        and details["predictions"] == []
    )


@pytest.mark.asyncio
async def test_evaluation_ownership_and_comparability(analytics):
    store, client = analytics
    version = uuid4()
    _, asset = record(
        store,
        {"algorithm": "dnn", "example": True, "config": {}},
        {
            "status": "succeeded",
            "bundle": {"canonical_uri": "/absent", "bundle_id": "sample"},
        },
    )
    with store.engine.begin() as db:
        db.execute(
            versions.insert().values(
                project="local",
                id=version,
                attempt_id=asset,
                details={"batch_supported": True},
                created_at=datetime.now(UTC),
            )
        )
    execution = {"model_version": str(version), "algorithm": "dnn", "example": True}
    evaluation = {
        "metrics": {"Accuracy": 0.82},
        "evaluated": 100,
        "seconds": 5,
        "throughput": 20,
        "confusion": [40, 10, 8, 42],
    }
    receipt = {
        "model_version": str(version),
        "status": "succeeded",
        "evaluation": evaluation,
        "sink": {"rows_written": 100},
    }
    _, valid = record(store, execution, receipt)
    _, partial = record(store, execution, {**receipt, "sink": {"rows_written": 120}})
    _, unconfirmed = record(store, execution, receipt, state="result_unconfirmed")
    _, other = record(store, {**execution, "model_version": str(uuid4())}, receipt)
    _, foreign = record(PlatformStore(store.engine, "outside"), execution, receipt)
    path = f"analytics/models/{asset}"
    summary = (await client.get(path)).raise_for_status().json()
    by_id = {r["id"]: r for r in summary["predictions"]}
    assert set(by_id) == {str(valid), str(partial), str(unconfirmed)}
    assert by_id[str(valid)]["benchmark"] and by_id[str(partial)]["benchmark"] is None
    assert not by_id[str(unconfirmed)]["has_evaluation"]
    assert (await client.get(f"{path}/evaluations/{valid}")).json() == evaluation
    for invalid in (other, foreign, unconfirmed):
        assert (await client.get(f"{path}/evaluations/{invalid}")).status_code == 404
    assert (await client.get("analytics/models")).json()["totals"]["batch"] == 1


def test_pr_groups_ties_and_residual_sign():
    labels = np.array([0, 1, 0, 1])
    tied = binary(labels, np.full(4, 0.5))
    assert tied["pr"] == [[0.0, 1.0], [1.0, 0.5]]
    assert tied["metrics"]["Average precision"] == 0.5
    assert binary(labels, labels)["metrics"]["Average precision"] == 1.0
    assert "pr" not in binary(np.ones(4), labels)
    hist = regression(labels, labels - 2)["residuals"]
    assert sum(hist["counts"]) == 4 and hist["edges"][0] > 0


@pytest.mark.asyncio
async def test_snapshot_limit_keeps_metrics_but_disables_ranking(analytics):
    from tributo_server.analytics import _history

    store, _ = analytics
    version = uuid4()
    snapshot = {"type": "iceberg", "snapshot_id": 42}
    evaluation = {"evaluated": 10, "metrics": {"Accuracy": 0.8, "KS": 0.6}}
    receipt = {
        "status": "succeeded",
        "model_version": str(version),
        "evaluation": evaluation,
        "sink": {"rows_written": 10},
    }
    keep = {"type": "filter_not_null", "column": "target"}
    ids = []
    for steps in ([keep], [keep, {"type": "limit", "count": 10}]):
        _, attempt = record(
            store,
            {
                "model_version": str(version),
                "algorithm": "xgboost",
                "dataset_revision": str(uuid4()),
                "label_column": "target",
                "request": {
                    "input": {"source": snapshot, "transforms": {"steps": steps}}
                },
            },
            receipt,
        )
        ids.append(attempt)
    rows = {item["id"]: item for item in _history(store, version)}
    assert rows[ids[0]]["benchmark"]
    assert rows[ids[1]]["benchmark"] is None
    assert rows[ids[1]]["metrics"] == evaluation["metrics"]


@pytest.mark.asyncio
async def test_fixed_test_split_is_comparable_only_with_full_coverage(analytics):
    from tributo_server.analytics import _history

    store, _ = analytics
    version = uuid4()
    for role in ("train", "test"):
        split = store.save(
            "dataset_plan",
            {
                "name": role,
                "split": {
                    "role": role,
                    "rows": 10,
                    "files": {"part": "a" * 64},
                    "id": "family",
                },
            },
        )
        record(
            store,
            {
                "model_version": str(version),
                "algorithm": "xgboost",
                "dataset_revision": str(split["revision"]),
                "label_column": "target",
            },
            {
                "status": "succeeded",
                "model_version": str(version),
                "evaluation": {"evaluated": 10, "metrics": {"Accuracy": 1}},
                "sink": {"rows_written": 10},
            },
        )
    assert [
        row["benchmark"] for row in _history(store, version) if row["benchmark"]
    ] == ["split/family/binary/target/10"]
