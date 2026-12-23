"""Integration tests against a disposable PostgreSQL database."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier
from uuid import uuid4

import httpx
import pytest
import sqlalchemy as sa
from tributo_server import source_metadata
from tributo_server.app import create_app
from tributo_server.platform_store import PlatformStore, migrate, postgres_engine
from tributo_server.run_store import AttemptSpec, RunStore, attempts
from tributo_server.tributo_platform_worker.contracts import (
    Column,
    Deployment,
    PlatformError,
)


@pytest.mark.asyncio
async def test_migrate_and_preserve_source_revisions_across_server_restart(monkeypatch):
    url = os.environ["TRIBUTO_TEST_PLATFORM_POSTGRES"]
    deployment = Deployment.model_validate(
        {
            "project": "source_" + uuid4().hex,
            "sources": {
                name: {
                    "dialect": "doris",
                    "host": "doris",
                    "port": 9030,
                    "database": name,
                    "metadata_ref": f"meta_{name}",
                    "worker_ref": f"worker_{name}",
                }
                for name in ("first", "second")
            },
        }
    )
    first = postgres_engine(url)
    try:
        migrate(first)
        store = PlatformStore(first, deployment.project)
        seen = []
        monkeypatch.setattr(
            source_metadata,
            "check_connection",
            lambda target: seen.append(target.metadata_ref),
        )
        monkeypatch.setattr(
            source_metadata,
            "list_columns",
            lambda target, table, **kwargs: (
                Column(name="signal", type="BIGINT"),
                Column(name="row_id", type="BIGINT"),
            ),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=create_app("test-token", store=store, deployment=deployment)
            ),
            base_url="http://localhost",
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            source = (
                (
                    await client.post(
                        "/api/platform/sources",
                        json={"name": "Connection", "target": "first"},
                    )
                )
                .raise_for_status()
                .json()
            )
            dataset = (
                (
                    await client.post(
                        "/api/platform/datasets",
                        json={
                            "name": "Dataset",
                            "source_revision": source["revision"],
                            "table": "sample",
                            "columns": ["signal", "row_id"],
                            "filters": {
                                "steps": [
                                    {
                                        "type": "filter_eq",
                                        "column": "signal",
                                        "value": 9007199254740993,
                                    }
                                ]
                            },
                        },
                    )
                )
                .raise_for_status()
                .json()
            )
            mapping = {
                "revision": dataset["revision"],
                "features": ["signal"],
                "identity": "row_id",
            }
            binding = (
                (
                    await client.post(
                        "/api/platform/bindings",
                        json={"workflow": "prediction", "roles": {"test": mapping}},
                    )
                )
                .raise_for_status()
                .json()
            )
            updated = (
                (
                    await client.put(
                        f"/api/platform/sources/{source['id']}",
                        json={
                            "name": "Connection",
                            "target": "second",
                        },
                    )
                )
                .raise_for_status()
                .json()
            )
            assert updated["id"] == source["id"]
            assert updated["revision"] != source["revision"]
            assert "target_config" not in updated
        assert seen == ["meta_first", "meta_second"]
    finally:
        first.dispose()

    second = postgres_engine(url)
    try:
        migrate(second)
        reopened = PlatformStore(second, deployment.project)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=create_app("test-token", store=reopened, deployment=deployment)
            ),
            base_url="http://localhost",
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            current = (
                (await client.get("/api/platform/sources")).raise_for_status().json()
            )
            assert [item["target"] for item in current] == ["second"]
            result = (
                (await client.get(f"/api/platform/datasets/{dataset['revision']}"))
                .raise_for_status()
                .json()
            )
            assert result["source_revision"] == source["revision"]
            assert (
                json.loads(result["filters_json"])["steps"][0]["value"]["value"]
                == 9007199254740993
            )
            saved = (
                (
                    await client.get(
                        "/api/platform/bindings", params={"workflow": "prediction"}
                    )
                )
                .raise_for_status()
                .json()
            )
            assert [item["revision"] for item in saved] == [binding["revision"]]
            loaded = (
                (await client.get(f"/api/platform/bindings/{binding['revision']}"))
                .raise_for_status()
                .json()
            )
            assert loaded["roles"]["test"]["features"] == ["signal"]
            assert loaded["roles"]["test"]["identity"] == "row_id"
        foreign = PlatformStore(second, "another_project")
        with pytest.raises(PlatformError, match="revision was not found"):
            foreign.read("dataset", dataset["revision"])
    finally:
        second.dispose()


def _attempt() -> AttemptSpec:
    attempt_id = uuid4()
    return AttemptSpec(
        attempt_id,
        f"tributo-train-{attempt_id.hex}",
        {"prefix": f"s3://training-fixture/{attempt_id.hex}/"},
    )


@pytest.fixture
def run_stores():
    url = os.environ["TRIBUTO_TEST_PLATFORM_POSTGRES"]
    project = f"training_{uuid4().hex}"
    first, second = postgres_engine(url), postgres_engine(url)
    try:
        migrate(first)
        yield (
            RunStore(PlatformStore(first, project)),
            RunStore(PlatformStore(second, project)),
        )
    finally:
        first.dispose()
        second.dispose()


def test_concurrent_create_and_claim_are_idempotent(run_stores):
    create_barrier = Barrier(2)
    claim_barrier = Barrier(2)
    duration = timedelta(minutes=1)

    def start(store):
        create_barrier.wait(timeout=5)
        run_id = store.create(uuid4(), "same", "a" * 64, {"version": 1}, _attempt())
        claim_barrier.wait(timeout=5)
        return run_id, store.claim(duration)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(start, run_stores))

    first, second = run_stores
    run_id, _ = results[0]
    assert results[1][0] == run_id
    (claim,) = [claim for _, claim in results if claim is not None]
    assert claim["run_id"] == run_id
    assert second.list()[0]["state"] == "pending_submission"
    assert [row["id"] for row in second.read(run_id)[1]] == [claim["id"]]
    with pytest.raises(PlatformError, match="different run"):
        first.create(uuid4(), "same", "b" * 64, {"version": 1}, _attempt())


def test_restart_preserves_intent_and_fences_expired_claim(run_stores):
    first, restarted = run_stores
    attempt = _attempt()
    duration = timedelta(minutes=1)
    run_id = first.create(uuid4(), "recover", "a" * 64, {"version": 1}, attempt)
    original = first.claim(duration)
    assert original is not None
    assert first.mark_submitting(original)
    assert not first.mark_submitting(original)
    first.cancel(run_id)

    with first.engine.begin() as connection:
        connection.execute(
            attempts.update()
            .where(attempts.c.project == first.project, attempts.c.id == attempt.id)
            .values(lease_until=sa.func.now() - timedelta(seconds=1))
        )
    assert not first.holds_claim(original)
    restored = restarted.claim(duration)
    assert restored is not None
    assert restored["id"] == original["id"]
    assert restored["generation"] == original["generation"] + 1
    assert restored["submission_id"] == attempt.submission_id
    assert restored["execution"] == attempt.execution
    assert restored["state"] == "submitting"
    assert restored["cancel_requested_at"] is not None
    assert not first.complete_check(original, "succeeded", receipt={"stale": True})
    assert restarted.complete_check(restored, "cancelled")

    next_attempt = _attempt()
    restarted.retry(run_id, next_attempt)
    _, history = first.read(run_id)
    assert [row["state"] for row in history] == ["pending_submission", "cancelled"]
    assert history[0]["execution"] == next_attempt.execution
    assert history[1]["receipt"] is None
    next_claim = first.claim(duration)
    assert next_claim is not None
    first.cancel(run_id)
    assert not first.mark_submitting(next_claim)
    assert restarted.read(run_id)[1][0]["state"] == "cancelled"


def test_rechecking_an_unconfirmed_result_keeps_the_original_attempt(run_stores):
    first, restarted = run_stores
    attempt = _attempt()
    run = first.create(uuid4(), "result", "a" * 64, {"version": 1}, attempt)
    claim = first.claim(timedelta(minutes=1))
    assert claim is not None
    assert first.mark_submitting(claim)
    assert first.complete_check(claim, "result_unconfirmed")
    with pytest.raises(PlatformError, match="failed or cancelled"):
        restarted.retry(run, _attempt())
    restarted.recheck_result(run)
    restored = restarted.claim(timedelta(minutes=1))
    assert restored is not None
    assert restored["id"] == attempt.id
    assert restored["state"] == "confirming"
    assert restored["submission_id"] == attempt.submission_id
