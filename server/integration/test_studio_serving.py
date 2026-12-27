"""Two named Studio applications on one disposable, loopback-only Ray cluster."""

import asyncio
import hashlib
import json
import os
import secrets
import socket
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np
import pytest
from ray.cluster_utils import Cluster
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.tree import DecisionTreeClassifier
from tributo_server.app import create_app
from tributo_server.model_api import _bundle_details, versions
from tributo_server.platform_store import PlatformStore, migrate, postgres_engine
from tributo_server.tributo_platform_worker.contracts import Deployment

from tests.serving.bundle_fixtures import build_test_bundle
from tributo.exporting.models import BundleRef
from tributo.exporting.runtime import BundleModelLoader


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def register(store, root, invert):
    data = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
    target = np.array([0, 1, 0, 1], dtype=np.int64)
    model = DecisionTreeClassifier(random_state=12).fit(
        data, 1 - target if invert else target
    )
    onnx = convert_sklearn(
        model,
        initial_types=[("float_input", FloatTensorType([None, 2]))],
        options={id(model): {"zipmap": False}},
    )
    folder = build_test_bundle(
        root,
        model_bytes=onnx.SerializeToString(),
        input_field_shape=("N", 2),
        output_field_shapes={"label": ("N",), "probabilities": ("N", 2)},
    )
    manifest = folder / "manifest.json"
    raw = json.loads(manifest.read_text())
    raw["bundle_id"] = "service-" + uuid4().hex
    manifest.write_text(json.dumps(raw))
    ref = BundleRef(
        canonical_uri=str(folder),
        bundle_id=raw["bundle_id"],
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    details = _bundle_details(ref, None)
    from tributo_server.run_store import AttemptSpec, RunStore, attempts

    version = uuid4()
    attempt = uuid4()
    RunStore(store).create(
        uuid4(),
        uuid4().hex,
        ref.manifest_sha256,
        {"kind": "training"},
        AttemptSpec(attempt, "fixture-" + attempt.hex, {"algorithm": "tree"}),
    )
    with store.engine.begin() as db:
        db.execute(
            attempts.update()
            .where(attempts.c.project == store.project, attempts.c.id == attempt)
            .values(state="succeeded")
        )
        db.execute(
            versions.insert().values(
                project=store.project,
                id=version,
                attempt_id=attempt,
                details=details,
                created_at=datetime.now(UTC),
            )
        )
    with BundleModelLoader().open(
        str(folder), expected_manifest_sha256=ref.manifest_sha256, use_case="batch"
    ) as runtime:
        expected = runtime.predict({"float_input": data[:2]})["probabilities"]
    return str(version), ref.bundle_id, expected


@pytest.mark.asyncio
@pytest.mark.timeout(540)
async def test_named_service_lifecycle(tmp_path, monkeypatch):
    engine = postgres_engine(os.environ["TRIBUTO_TEST_PLATFORM_POSTGRES"])
    migrate(engine)
    store = PlatformStore(engine, "serve_" + uuid4().hex)
    first = register(store, tmp_path / "first", False)
    other = register(store, tmp_path / "other", True)
    assert not np.array_equal(first[2], other[2])
    port, proxy = _port(), _port()
    root = Path(os.environ["TRIBUTO_TEST_RAY_TMPDIR"])
    deployment = Deployment.model_validate(
        {
            "project": store.project,
            "sources": {},
            "clusters": {
                "serve": {
                    "instance": "head",
                    "environment": "cpu",
                    "dashboard": f"http://127.0.0.1:{port}",
                    "serving": {
                        "prefix": "scoring",
                        "port": proxy,
                        "model_roots": [str(tmp_path)],
                    },
                }
            },
        }
    )
    import sys

    if sys.platform == "darwin":
        # Ray 2.59 forks the dashboard module before its first native Arrow import.
        # Load Arrow in this test's forkserver first, preserving macOS fork checks.
        preload = root / "dashboard_preload"
        preload.mkdir()
        (preload / "sitecustomize.py").write_text(
            "import sys\nif any('multiprocessing.forkserver import main' in a for a in sys.orig_argv):\n    import pyarrow\n"
        )
        monkeypatch.setenv("PYTHONPATH", str(preload), prepend=os.pathsep)
    monkeypatch.setenv("RAY_TMPDIR", str(root))
    monkeypatch.setenv("RAY_USAGE_STATS_ENABLED", "0")
    monkeypatch.setenv("TRIBUTO_PLATFORM_CONFIG", deployment.model_dump_json())
    cluster = Cluster(shutdown_at_exit=False)
    token = secrets.token_urlsafe(24)
    try:
        cluster.add_node(
            num_cpus=5,
            include_dashboard=True,
            dashboard_port=port,
            dashboard_agent_listen_port=_port(),
            dashboard_host="127.0.0.1",
            node_ip_address="127.0.0.1",
            temp_dir=str(root / "ray"),
        )

        def connect():
            app = create_app(
                token, store=PlatformStore(engine, store.project), deployment=deployment
            )
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost/api/platform/",
                headers={"Authorization": "Bearer " + token},
            )

        async def request(client, route, body):
            response = await client.post("services" + route, json=body)
            assert response.is_success, (response.status_code, response.text)
            return response.json()

        async def execute(client, name, old=None, **action):
            body = {
                "target": "serve",
                "name": name,
                "request_key": str(uuid4()),
                "base": old["revision"] if old else None,
                **action,
            }
            row = await request(client, "", body)
            assert (await request(client, "", body))["id"] == row["id"]
            deadline = time.monotonic() + 80
            while row["state"] == "submitted" and time.monotonic() < deadline:
                await asyncio.sleep(1)
                row = await request(client, "/" + row["id"] + "/refresh", {})
            print("operation", row["action"], name, row["state"], flush=True)
            assert row["state"] == ("stopped" if action.get("stop") else "ready")
            return row

        async def check(client, row, model):
            result = await request(
                client, "/" + row["id"] + "/test", {"features": [[0, 0], [1, 0]]}
            )
            assert result["bundle_id"] == model[1]
            np.testing.assert_allclose(result["predictions"], model[2], atol=1e-6)
            records = (
                (await client.get("services")).raise_for_status().json()["services"]
            )
            current = next(item for item in records if item["id"] == row["id"])
            assert current["state"] == "verified"
            assert (
                current["route"] == row["route"]
                and current["model_version"] == model[0]
            )
            return current

        async with connect() as client:
            a = await check(
                client, await execute(client, "alpha", model_version=first[0]), first
            )
            b = await check(
                client, await execute(client, "beta", model_version=other[0]), other
            )
            bad = await client.post(
                "services/" + a["id"] + "/test", json={"features": [[1, 2, 3]]}
            )
            assert bad.status_code == 422
        async with httpx.AsyncClient(trust_env=False) as direct:
            response = await direct.post(
                f"http://127.0.0.1:{proxy}/scoring/beta", json={"features": [[1, 0]]}
            )
            assert response.raise_for_status().json()["bundle_id"] == other[1]
        async with connect() as client:
            checked = await request(client, "/" + a["id"] + "/refresh", {})
            assert (
                checked["state"] == "verified" and checked["revision"] == a["revision"]
            )
            typed = await request(
                client,
                "/" + a["id"] + "/test",
                {
                    "inputs": [
                        {
                            "name": "float_input",
                            "datatype": "float32",
                            "shape": [0, 2],
                            "data": [0, 0, 1, 0],
                        }
                    ]
                },
            )
            np.testing.assert_allclose(
                typed["predictions"], first[2], rtol=1e-6, atol=1e-7
            )
            original = a["revision"]
            wrong = await client.post(
                "services",
                json={
                    "target": "serve",
                    "name": "alpha",
                    "request_key": str(uuid4()),
                    "base": original,
                    "restore": b["revision"],
                },
            )
            assert wrong.status_code == 422
            a = await check(
                client, await execute(client, "alpha", a, model_version=other[0]), other
            )
            await check(client, b, other)
            a = await check(
                client, await execute(client, "alpha", a, restore=original), first
            )
            await check(client, b, other)
            await execute(client, "alpha", a, stop=True)
            await check(client, b, other)
            await execute(client, "beta", b, stop=True)
    finally:
        cluster.shutdown()
        engine.dispose()
