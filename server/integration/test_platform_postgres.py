"""Integration tests against a disposable PostgreSQL database."""

import json
import os
from uuid import uuid4

import httpx
import pytest
from tributo_server import source_metadata
from tributo_server.app import create_app
from tributo_server.platform_store import PlatformStore, migrate, postgres_engine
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
