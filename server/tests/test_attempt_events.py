"""Attempt-local events, log cursors, projection and recovery without live jobs."""

from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
import sqlalchemy as sa
from tributo_server.app import create_app
from tributo_server.local import local_deployment
from tributo_server.monitoring import (
    attempt_logs,
    metric_history,
    recorded_points,
    snapshot,
)
from tributo_server.platform_store import PlatformStore, database_engine, migrate
from tributo_server.run_store import AttemptSpec, RunStore
from tributo_server.tributo_platform_worker.contracts import PlatformError


@pytest.fixture
def platform(tmp_path):
    engine = database_engine(
        sa.URL.create("sqlite", database=str(tmp_path / "events.db"))
    )
    try:
        migrate(engine)
        yield PlatformStore(engine, "local")
    finally:
        engine.dispose()


def spec():
    return AttemptSpec(uuid4(), str(uuid4()), {"algorithm": "dnn", "log_level": "INFO"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "route"), [("training", "runs"), ("prediction", "predictions")]
)
async def test_incremental_log_recovery(platform, tmp_path, kind, route):
    store = RunStore(platform, kind=kind)
    first = spec()
    run = store.create(uuid4(), "first", "b" * 64, {"kind": kind}, first)
    claim = store.claim(timedelta(minutes=1))
    assert store.mark_submitting(claim)
    source = (
        "\n".join(f"Optimization round {i} loss=0.42" for i in range(1, 621)) + "\n"
    )
    client = SimpleNamespace(get_job_logs=lambda _: source)
    job = SimpleNamespace(submission_id="job", log_level="INFO")
    info = SimpleNamespace(
        status=SimpleNamespace(value="RUNNING"), start_time=1000, end_time=None
    )
    update = snapshot(client, job, claim, info)
    store.mark_submission_confirmed(claim, update)
    store.mark_submission_confirmed(claim, update)
    store.complete_check(claim, "running")
    source += '(worker pid=42) INFO phase active\nINFO token=private\nFile "/private/user/module.py", line 3, in train\nValueError: private\n'
    source += '{"timestamp":"2026-01-02T12:01:03+00:00","level":"INFO","logger":"tributo.data","event":"tributo.ingestion.plan_ready","phase":"ingestion","token":"private"}\n'
    source += "INFO Cookie: sid=sample-session\r\n"
    source += "(worker pid=42) WARNING Set-Cookie: sid=sample-worker\n"
    source += '{"logger":"tributo.data","level":"INFO","message":"checked","Cookie":"sid=sample-json"}\n'
    claim = store.claim(timedelta(minutes=1))
    store.mark_submission_confirmed(claim, snapshot(client, job, claim, info))
    store.complete_check(claim, "failed", diagnostic="Training failed.")
    app = create_app(
        "",
        store=PlatformStore(platform.engine, "local"),
        deployment=local_deployment(tmp_path),
        local_preview=True,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://localhost/api/platform/",
    ) as api:
        path = f"{route}/{run}/attempts/{first.id}/logs"
        cursor = 0
        entries = []
        while True:
            data = (
                (await api.get(path, params={"after": cursor, "limit": 120}))
                .raise_for_status()
                .json()
            )
            assert len(data["entries"]) <= 120
            entries.extend(data["entries"])
            cursor = data["cursor"]
            if not data["more"]:
                break
        assert (await api.get(path, params={"after": cursor})).json()["entries"] == []
        assert (await api.get(path, params={"after": -1})).status_code == 422
        assert (
            await api.get(path.replace(str(first.id), str(uuid4())))
        ).status_code == 404
    assert [r["id"] for r in entries] == sorted({r["id"] for r in entries})
    assert len([r for r in entries if r["message"].startswith("Round ")]) == 620
    assert entries[0]["phase"] == "submitted" and entries[-1]["phase"] == "failed"
    structured = [r for r in entries if r["phase"] != "raw"]
    raw = "".join(r["message"] for r in entries if r["phase"] == "raw")
    assert "sample-" not in str(entries)
    assert "[redacted]\r\n" in raw
    assert any(
        r["component"] == "Worker"
        and r["level"] == "WARNING"
        and r["message"] == "[redacted]"
        for r in structured
    )
    assert "private" not in str(structured)
    assert "token=private" not in raw and '"token":"private"' not in raw
    assert 'File "/private/user/module.py", line 3, in train' in raw
    assert raw.count("Optimization round ") == 620
    assert "module.py:3" in str(entries)
    assert any(r["component"] == "Worker" for r in entries)
    assert any(r["component"] == "SDK" and r["phase"] == "loading" for r in entries)
    with pytest.raises(PlatformError):
        attempt_logs(
            RunStore(PlatformStore(platform.engine, "other"), kind=kind), run, first.id
        )
    latest = store.read(run)[1][0]
    assert "sample-" not in str(latest["monitor"])
    assert (
        len(
            recorded_points(metric_history(platform, first.id, latest["monitor"]))[
                "loss"
            ]
        )
        == 620
    )
    retry = spec()
    store.retry(run, retry)
    store.cancel(run, retry.id)
    assert "Round " not in str(attempt_logs(store, run, retry.id))
    assert "Cancellation requested" in str(attempt_logs(store, run, retry.id))
    assert "Round 620" in str(attempt_logs(store, run, first.id, limit=2000))


def test_legacy_fallback_and_log_level(platform):
    store = RunStore(platform)
    attempt = spec()
    run = store.create(uuid4(), "legacy", "a" * 64, {}, attempt)
    from tributo_server.attempt_events import events
    from tributo_server.run_store import attempts

    with platform.engine.begin() as db:
        db.execute(events.delete().where(events.c.attempt_id == attempt.id))
        db.execute(
            attempts.update()
            .where(attempts.c.id == attempt.id)
            .values(
                monitor={"lines": ["INFO Epoch 1/1"]},
                stages=["pending_submission", "running", "failed"],
                state="failed",
            )
        )
    result = attempt_logs(store, run, attempt.id)
    assert result["legacy"] and "INFO Epoch 1/1" in result["lines"]
    assert result["entries"][1]["at"] is None
    job = SimpleNamespace(submission_id="a", log_level="WARNING")
    data = snapshot(
        SimpleNamespace(get_job_logs=lambda _: "INFO hello\nWARNING full disk\n"),
        job,
        {},
        SimpleNamespace(status=SimpleNamespace(value="RUNNING")),
    )
    assert data["lines"] == ["WARNING full disk"]


def test_raw_stream_keeps_exact_lines_and_buffers_incomplete_sensitive_values():
    source = (
        "  hello\t  \r\n\n\x1b[32mDEBUG text\x1b[0m\n(worker pid=542) INFO \u6570\u636e\n"
        + ("a" * 5000)
        + "\n"
    )
    client = SimpleNamespace(get_job_logs=lambda _: source)
    job = SimpleNamespace(submission_id="job", log_level="ERROR")
    info = SimpleNamespace(status=SimpleNamespace(value="RUNNING"))

    def capture(previous):
        data = snapshot(client, job, {"monitor": previous}, info)
        return data, "".join(
            r["message"] for r in data["_entries"] if r["phase"] == "raw"
        )

    expected = source
    source += "  password=sh"
    first, text = capture({})
    assert text == expected
    source += "ould-not-leak\nkeyless message"
    second, text = capture(first)
    assert text == "[redacted]\n"
    info.status.value = "SUCCEEDED"
    third, text = capture(second)
    assert text == "keyless message"
    assert capture(third)[1] == ""
