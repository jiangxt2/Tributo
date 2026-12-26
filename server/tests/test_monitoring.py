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
