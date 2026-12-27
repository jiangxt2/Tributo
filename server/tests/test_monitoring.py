"""Exercise persisted attempt monitoring and numerical charts without Ray jobs."""

from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sqlalchemy as sa
from tributo_server.app import create_app
from tributo_server.local import local_deployment
from tributo_server.monitoring import recorded_series, safe_lines, snapshot
from tributo_server.platform_store import PlatformStore, database_engine, migrate
from tributo_server.run_store import AttemptSpec, RunStore
from tributo_server.tributo_platform_worker.evaluation import (
    binary,
    regression,
    summarize,
    uplift,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,route", [("training", "runs"), ("prediction", "predictions")]
)
async def test_recheck_cannot_queue_work_on_a_stopped_local_runtime(
    tmp_path, kind, route, monkeypatch
):
    from tributo_server.local import local_workspace

    run = uuid4()
    with local_workspace(tmp_path, False) as (store, _, _):
        history = RunStore(store, kind=kind)
        history.create(
            run,
            "test",
            "a" * 64,
            {"kind": kind},
            AttemptSpec(uuid4(), "job", {"cluster_id": "old"}),
        )
        claim = history.claim(timedelta(minutes=1))
        history.complete_check(claim, "running")
    with local_workspace(tmp_path, False) as (store, deployment, runtime):
        app = create_app(
            "",
            store=store,
            deployment=deployment,
            local_preview=True,
            start_runtime=runtime.start,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost/api/platform/",
        ) as client:
            path = f"{route}/{run}/recheck-result"
            assert (await client.post(path)).status_code == 409
            assert runtime.thread is None
            deployment.clusters["local"] = deployment.clusters["local"].model_copy(
                update={"dashboard": "http://127.0.0.1:8265"}
            )
            cluster = "new"
            monkeypatch.setattr(
                "tributo_server.platform_probe.ProbeClient",
                lambda _: SimpleNamespace(cluster_id=lambda: cluster),
            )
            assert (await client.post(path)).status_code == 409
            history = RunStore(store, kind=kind)
            assert history.read(run)[1][0]["state"] == "result_unconfirmed"
            cluster = "old"
            assert (await client.post(path)).status_code == 202
            assert [a["state"] for a in history.read(run)[1]] == ["confirming"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "route"), [("training", "runs"), ("prediction", "predictions")]
)
async def test_monitor_after_reopening_store(tmp_path, kind, route):
    engine = database_engine(
        sa.URL.create("sqlite", database=str(tmp_path / "monitor.db"))
    )
    try:
        migrate(engine)
        platform = PlatformStore(engine, "local")
        store = RunStore(platform, kind=kind)
        run, attempt = uuid4(), uuid4()
        execution = {
            "algorithm": "dnn",
            "log_level": "DEBUG",
            "workers": 2,
            "cpus_per_worker": 1,
        }
        store.create(
            run,
            "test",
            "a" * 64,
            {"kind": kind},
            AttemptSpec(attempt, "submission", execution),
        )
        claim = store.claim(timedelta(minutes=1))
        store.mark_submission_confirmed(claim, {"lines": ["INFO Epoch 1/2"]})
        store.complete_check(claim, "running")
        app = create_app(
            "",
            store=PlatformStore(engine, "local"),
            deployment=local_deployment(tmp_path),
            local_preview=True,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost/api/platform/",
        ) as client:
            active = (await client.get(route + "/active")).raise_for_status().json()
            assert len(active) == 1 and active[0]["attempt_id"] == str(attempt)
            assert active[0]["log_level"] == "DEBUG"
            base = f"{route}/{run}"
            assert (
                await client.post(f"{base}/cancel?attempt_id={uuid4()}")
            ).status_code == 409
            assert store.active()[0]["cancel_requested"] is False
            for _ in range(2):
                assert (
                    await client.post(f"{base}/cancel?attempt_id={attempt}")
                ).status_code == 202
            assert store.active()[0]["cancel_requested"]
            claim = store.claim(timedelta(minutes=1))
            store.complete_check(claim, "cancelled")
            assert not store.active()
            logs = (
                (await client.get(f"{base}/attempts/{attempt}/logs"))
                .raise_for_status()
                .json()
            )
            assert "INFO Epoch 1/2" in logs["lines"]
            assert logs["lines"][-1] == "INFO cancelled"
    finally:
        engine.dispose()


def test_recognized_logs_preserve_all_entries_without_forwarding_job_text():
    raw = "password=secret\nTRIBUTO_PLATFORM_TRAINING_RESULT secret\nTorch epoch 1 of 3 secret\nStarting execution of Dataset secret\n"
    assert safe_lines(raw) == ["INFO Epoch 1/3", "DEBUG Reading dataset"]
    assert safe_lines(raw * 500) == ["INFO Epoch 1/3", "DEBUG Reading dataset"] * 500
    rounds = safe_lines("Optimization round 1 loss=0.6\nOptimization round 2 loss=0.3")
    assert recorded_series({"lines": rounds}) == {"loss": [0.6, 0.3]}
    boosted = safe_lines(
        "[4] train-logloss:0.6 validation-logloss:0.7 private=never\n[6] train-logloss:0.4 validation-logloss:0.5"
    )
    assert "private" not in str(boosted)
    assert recorded_series({"lines": boosted}) == {
        "train-logloss": [0.6, 0.4],
        "validation-logloss": [0.7, 0.5],
    }
    assert (
        recorded_series({"lines": [*boosted, "INFO Trial started", boosted[0]]}) == {}
    )
    client = SimpleNamespace(get_job_logs=lambda _: raw)
    info = SimpleNamespace(status=SimpleNamespace(value="RUNNING"))
    execution = SimpleNamespace(submission_id="s", log_level="INFO")
    data = snapshot(client, execution, {}, info)
    assert data["lines"] == ["INFO Epoch 1/3"]
    assert (
        snapshot(client, execution, {"monitor": data}, info)["last_progress"]
        == data["last_progress"]
    )


@pytest.mark.parametrize("task", ["regression", None])
def test_xgboost_regression_uses_task_or_legacy_signature(tmp_path, task):
    pq.write_table(
        pa.table({"target": [0, 1], "score": [[0.2], [0.8]]}),
        tmp_path / "part.parquet",
    )
    tensor = SimpleNamespace(tensor_name="prediction", column="score")
    execution = SimpleNamespace(
        algorithm="xgboost",
        task_type=task,
        example=False,
        label_column="target",
        output=tmp_path,
        request=SimpleNamespace(output_binding=SimpleNamespace(tensors=[tensor])),
    )
    manifest = SimpleNamespace(rows=2, fragments=[SimpleNamespace(name="part.parquet")])
    result = summarize(execution, manifest, 1)
    assert result["metrics"] == pytest.approx({"RMSE": 0.2, "MAE": 0.2, "R²": 0.84})
    assert "roc" not in result and "confusion" not in result
    execution.algorithm = "unknown"
    if task:
        assert summarize(execution, manifest, 1)["metrics"] == result["metrics"]
    else:
        assert "metrics" not in summarize(execution, manifest, 1)


def test_dnn_task_metadata_distinguishes_raw_regression_from_legacy_logits(tmp_path):
    pq.write_table(
        pa.table({"target": [0, 1], "score": [[-2.0], [3.0]]}),
        tmp_path / "part.parquet",
    )
    tensor = SimpleNamespace(tensor_name="output", column="score")
    execution = SimpleNamespace(
        algorithm="dnn",
        task_type="regression",
        example=False,
        label_column="target",
        output=tmp_path,
        request=SimpleNamespace(output_binding=SimpleNamespace(tensors=[tensor])),
    )
    manifest = SimpleNamespace(rows=2, fragments=[SimpleNamespace(name="part.parquet")])
    result = summarize(execution, manifest, 1)
    assert result["metrics"] == pytest.approx({"RMSE": 2.0, "MAE": 2.0, "R²": -15.0})
    assert "confusion" not in result
    execution.task_type = None
    assert summarize(execution, manifest, 1)["metrics"]["Accuracy"] == 1.0


def test_undefined_binary_metrics_are_omitted():
    metrics = binary(np.zeros(2), np.zeros(2))["metrics"]
    assert metrics == {"Accuracy": 1.0}
    metrics = binary(np.array([0, 1]), np.zeros(2))["metrics"]
    assert "Precision" not in metrics
    assert metrics["Recall"] == metrics["F1"] == 0


def test_simulated_uplift_uses_outcome_instead_of_forest_label(tmp_path):
    ids = [1, 2, 3, 4]
    pq.write_table(
        pa.table(
            {
                "row_id": ids,
                "treatment": [1, 0, 1, 0],
                "outcome": [1, 0, 0, 1],
                "label": [0, 1, 1, 0],
            }
        ),
        tmp_path / "truth.parquet",
    )
    pq.write_table(
        pa.table({"row_id": ids, "cate": [0.9, 0.8, 0.2, 0.1]}),
        tmp_path / "result.parquet",
    )
    execution = SimpleNamespace(
        output=tmp_path,
        example=True,
        algorithm="x_learner",
        task_type="causal_effect_estimation",
        label_column=None,
        request=SimpleNamespace(
            input=SimpleNamespace(
                source=SimpleNamespace(path=tmp_path / "inference.parquet")
            ),
            output_binding=SimpleNamespace(
                tensors=[SimpleNamespace(tensor_name="cate", column="cate")]
            ),
        ),
    )
    manifest = SimpleNamespace(
        rows=4, fragments=[SimpleNamespace(name="result.parquet")]
    )
    result = summarize(execution, manifest, 1)
    assert result["metrics"]["AUUC"] > 0


def test_scores_and_unmatched_truth(tmp_path):
    y = np.array([0, 1, 0, 1])
    assert binary(y, np.full(4, 0.5))["metrics"]["AUC"] == 0.5
    assert binary(y, y.astype(float))["metrics"]["F1"] == 1
    assert "AUC" not in binary(np.ones(4), np.ones(4))["metrics"]
    assert regression(y, y)["metrics"]["R²"] == 1
    assert "Qini" in uplift(y, np.arange(4), y)["metrics"]
    pq.write_table(
        pa.table({"row_id": [1, 2], "label": [0, 1]}), tmp_path / "truth.parquet"
    )
    pq.write_table(
        pa.table({"row_id": [2, 1], "p": [[0.1, 0.9], [0.9, 0.1]]}),
        tmp_path / "result.parquet",
    )
    execution = SimpleNamespace(
        output=tmp_path,
        example=True,
        algorithm="random_forest",
        task_type=None,
        label_column=None,
        request=SimpleNamespace(
            input=SimpleNamespace(
                source=SimpleNamespace(path=tmp_path / "inference.parquet")
            ),
            output_binding=SimpleNamespace(
                tensors=[SimpleNamespace(tensor_name="probabilities", column="p")]
            ),
        ),
    )
    manifest = SimpleNamespace(
        rows=2, fragments=[SimpleNamespace(name="result.parquet")]
    )
    metrics = summarize(execution, manifest, 0.5)
    assert metrics["metrics"]["AUC"] == 1 and metrics["throughput"] == 4
    assert metrics["confusion"] == [1, 0, 0, 1]
    pq.write_table(
        pa.table({"row_id": [2, 2], "label": [0, 1]}), tmp_path / "truth.parquet"
    )
    with pytest.raises(ValueError, match="Unmatched"):
        summarize(execution, manifest, 1)
    execution.example = False
    assert "metrics" not in summarize(execution, manifest, 1)
