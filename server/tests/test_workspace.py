"""Workspace persistence with real SQLite and no execution services."""

from uuid import uuid4

import httpx
import pytest
import sqlalchemy as sa
from tributo_server.app import create_app
from tributo_server.local import local_deployment
from tributo_server.platform_store import PlatformStore, database_engine, migrate


@pytest.fixture
def workspace(tmp_path):
    engine = database_engine(sa.URL.create("sqlite", database=str(tmp_path / "ui.db")))
    migrate(engine)

    def client(project="local"):
        app = create_app(
            "",
            local_preview=True,
            local_dir=tmp_path,
            store=PlatformStore(engine, project),
            deployment=local_deployment(tmp_path).model_copy(
                update={"project": project}
            ),
        )
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost/api/platform/",
        )

    yield client
    engine.dispose()


@pytest.mark.asyncio
async def test_check_ticket_and_saved_revision(workspace, tmp_path):
    spec = {"kind": "local", "name": "Disk", "root": str(tmp_path)}
    ticket = uuid4()
    async with workspace() as client:
        result = (
            (await client.post(f"connections/check?ticket={ticket}", json=spec))
            .raise_for_status()
            .json()
        )
        saved = (
            (await client.post(f"connections?ticket={ticket}", json=spec))
            .raise_for_status()
            .json()
        )
        assert "checked_at" in result
    async with workspace() as client:
        data = (await client.get("connections")).json()["items"][0]
        assert data["last_check"] == {
            "passed": True,
            "checked_at": result["checked_at"],
        }
        changed = {**spec, "root": str(tmp_path / "missing")}
        updated = (
            (
                await client.put(
                    f"connections/{saved['id']}?ticket={ticket}", json=changed
                )
            )
            .raise_for_status()
            .json()
        )
        assert "last_check" not in (await client.get("connections")).json()["items"][0]
        assert (
            await client.post(f"connections/{updated['revision']}/check")
        ).status_code == 502
        (tmp_path / "missing").mkdir()
    async with workspace() as client:
        row = (await client.get("connections")).json()["items"][0]
        assert not row["last_check"]["passed"]
        (await client.post(f"connections/{row['revision']}/check")).raise_for_status()
        assert (await client.get("connections")).json()["items"][0]["last_check"][
            "passed"
        ]
    async with workspace("other") as other:
        assert not (await other.get("connections")).json()["items"]
        assert (
            await other.post(f"connections/{updated['revision']}/check")
        ).status_code == 404


@pytest.mark.asyncio
async def test_modified_input_cannot_take_another_check(workspace, tmp_path):
    spec = {"kind": "local", "root": str(tmp_path)}
    async with workspace() as client:
        ticket = uuid4()
        (
            await client.post(f"connections/check?ticket={ticket}", json=spec)
        ).raise_for_status()
        (
            await client.post(
                f"connections?ticket={ticket}",
                json={**spec, "root": str(tmp_path / "other")},
            )
        ).raise_for_status()
        assert "last_check" not in (await client.get("connections")).json()["items"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["training", "prediction"])
async def test_explicit_drafts_are_scoped_and_lossless(workspace, kind):
    raw = '{"n":9007199254740993,"rate":2.00}'
    content = (
        {"configuration": {"raw": raw}, "setup": {"step": "Review", "tune": True}}
        if kind == "training"
        else {"model": "version", "inputDraft": raw, "cpus": "2"}
    )
    body = {"name": "dnn", "kind": kind, "content": content}
    async with workspace() as client:
        saved = (await client.post("drafts", json=body)).raise_for_status().json()
        latest = (
            (await client.post("drafts?entity=" + saved["id"], json=body))
            .raise_for_status()
            .json()
        )
        assert saved["id"] == latest["id"] and saved["revision"] != latest["revision"]
    path = f"drafts/{latest['revision']}?kind={kind}"
    async with workspace() as client:
        items = (await client.get("drafts?kind=" + kind)).json()
        assert len(items) == 1 and "content" not in items[0]
        assert (await client.get(path)).raise_for_status().json()["content"] == content
        for raw in [
            '{"password":"not-a-real-value"}',
            '{"path":"s3://example/a?X-Amz-Signature=example"}',
            '{"secret_access_key":"invalid"}',
        ]:
            response = await client.post(
                "drafts", json={**body, "content": {"configuration": {"raw": raw}}}
            )
            assert response.status_code == 422
        assert len((await client.get("drafts?kind=" + kind)).json()) == 1
    async with workspace("other") as client:
        assert (await client.get(path)).status_code == 404
        assert not (await client.get("drafts?kind=" + kind)).json()
