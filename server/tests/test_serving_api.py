"""Ownership and immutable version rules for the Studio serving API."""

from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from tributo_server.app import create_app
from tributo_server.platform_store import PlatformStore, database_engine, migrate
from tributo_server.tributo_platform_worker.contracts import Deployment, ServingPolicy
from tributo_server.tributo_platform_worker.online import inspect_app, verify_owner


@pytest.mark.parametrize("path", ["/score", "/score/demo", "/score/demo/nested", "/"])
def test_protect_overlapping_apps(path):
    data = {"applications": {"external": {"route_prefix": path}}}
    with pytest.raises(ValueError, match="Overlapping"):
        inspect_app(data, SimpleNamespace(app="owned", route="/score/demo"), 8555)


def test_refuse_external_generation_and_public_proxy():
    app = {"route_prefix": "/demo/a", "last_deployed_time_s": 1.5}
    cmd = SimpleNamespace(app="owned", route="/demo/a")
    details = {
        "applications": {"owned": app},
        "http_options": {"host": "0.0.0.0", "port": 8555},
    }
    with pytest.raises(ValueError, match="loopback"):
        inspect_app(details, cmd, 8555)
    details["http_options"]["host"] = "127.0.0.1"
    verify_owner(inspect_app(details, cmd, 8555), 1.5)
    with pytest.raises(ValueError, match="outside"):
        verify_owner(app, 2.0)
    with pytest.raises(ValueError, match="outside"):
        verify_owner(app, None)
    app["deployed_app_config"] = {}
    with pytest.raises(ValueError, match="controller"):
        inspect_app(details, cmd, 8555)


def test_storage_policy_is_path_scoped(tmp_path):
    allowed = tmp_path / "public"
    allowed.mkdir()
    (allowed / "escape").symlink_to(tmp_path)
    policy = ServingPolicy(
        prefix="score", port=8765, model_roots=[str(allowed), "s3://models/foo"]
    )
    assert policy.allows((allowed / "bundle").as_uri())
    assert not policy.allows(str(allowed / "escape" / "unrelated"))
    assert policy.allows("s3://models/foo/versions/v1")
    assert not policy.allows("s3://models/foobar/v1")
    with pytest.raises(ValueError):
        policy.allows("s3://models/foo/%2e%2e/v1")


@pytest.mark.asyncio
async def test_project_scope_unknown_deployment_and_unconfigured_target(tmp_path):
    engine = database_engine("sqlite:///" + str(tmp_path / "store.sqlite"))
    migrate(engine)
    try:
        project = PlatformStore(engine, "p")
        other = PlatformStore(engine, "other")
        secret = other.save("studio_service", {"name": "other"})
        deployment = Deployment.model_validate(
            {
                "project": "p",
                "sources": {},
                "clusters": {
                    "cpu": {
                        "instance": "head",
                        "environment": "cpu",
                        "dashboard": "http://127.0.0.1:8255",
                        "serving": {
                            "prefix": "demo",
                            "port": 8222,
                            "model_roots": [str(tmp_path)],
                        },
                    }
                },
            }
        )
        app = create_app("fixture", store=project, deployment=deployment)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost/api/platform/",
        ) as client:
            assert (await client.get("services")).status_code == 401
            client.headers["Authorization"] = "Bearer fixture"
            assert (await client.get("services")).json() == {
                "targets": ["cpu"],
                "services": [],
            }
            assert (
                await client.get("services/" + str(secret["id"]) + "/history")
            ).status_code == 404
            response = await client.post(
                "services",
                json={
                    "name": "score",
                    "target": "other",
                    "request_key": str(uuid4()),
                    "model_version": str(uuid4()),
                },
            )
            assert response.status_code == 403
            assert not project.list("studio_service")
    finally:
        engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "missing", [False, True], ids=["response-lost", "submission-lost"]
)
async def test_reconcile_lost_response_and_fence_stale_writers(
    tmp_path, monkeypatch, missing
):
    import json

    from tributo_server import serving_api

    from tributo.exporting.models import BundleRef

    engine = database_engine("sqlite:///" + str(tmp_path / "service.sqlite"))
    migrate(engine)
    store = PlatformStore(engine, "team")
    deployment = Deployment.model_validate(
        {
            "project": "team",
            "sources": {},
            "clusters": {
                "cpu": {
                    "instance": "head",
                    "environment": "env",
                    "dashboard": "http://127.0.0.1:8265",
                    "serving": {
                        "prefix": "test",
                        "port": 8666,
                        "model_roots": [str(tmp_path)],
                    },
                }
            },
        }
    )
    calls = []
    observed = {}

    class Jobs:
        def cluster_id(self):
            return "original"

        def submit_job(self, **kwargs):
            calls.append(kwargs)
            raise TimeoutError("lost")

        def get_job_info(self, job):
            if missing and not observed:
                raise serving_api.RayJobNotFound("missing")
            return SimpleNamespace(
                submission_id=job,
                metadata=calls[-1]["metadata"],
                status=SimpleNamespace(value="SUCCEEDED"),
            )

        def get_job_logs(self, job):
            cmd = json.loads(
                calls[-1]["runtime_env"]["env_vars"]["TRIBUTO_STUDIO_SERVICE"]
            )
            return "STUDIO_SERVE_RESULT " + json.dumps(
                {"app": cmd["app"], "revision": 7.0}
            )

    monkeypatch.setattr(serving_api, "ProbeClient", lambda _: Jobs())
    monkeypatch.setattr(serving_api, "_inspect", lambda *_: observed or None)
    monkeypatch.setattr(
        serving_api,
        "_model",
        lambda *_: (
            BundleRef(
                canonical_uri=str(tmp_path / "model"),
                bundle_id="immutable",
                manifest_sha256="1" * 64,
            ),
            None,
        ),
    )
    monkeypatch.setattr(
        serving_api, "_probe", lambda *_: {"bundle_id": "immutable", "predictions": [1]}
    )
    try:
        app = create_app("fixture", store=store, deployment=deployment)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost/api/platform/",
            headers={"Authorization": "Bearer fixture"},
        ) as client:
            change = {
                "name": "alpha",
                "target": "cpu",
                "request_key": str(uuid4()),
                "model_version": str(uuid4()),
            }
            row = (await client.post("services", json=change)).raise_for_status().json()
            assert row["state"] == "submitted" and "notice" in row
            assert (await client.post("services", json=change)).json()["id"] == row[
                "id"
            ]
            assert len(calls) == 1
            stale = {**change, "base": row["revision"], "request_key": str(uuid4())}
            assert (await client.post("services", json=stale)).status_code == 409
            path = "services/" + row["id"]
            if missing:
                lost = (await client.post(path + "/refresh")).raise_for_status().json()
                assert lost["state"] == "missing" and len(calls) == 1
                recover = path + "/recover?base=" + lost["revision"]
                recovered = (await client.post(recover)).raise_for_status().json()
                assert recovered["state"] == "submitted" and len(calls) == 2
                assert calls[0] == calls[1]
                assert (await client.post(recover)).status_code == 409
                # The recovery request can still be in flight when Jobs returns 404.
                pending = (
                    (await client.post(path + "/refresh")).raise_for_status().json()
                )
                assert pending["state"] == "unknown"
                assert (await client.post(path + "/refresh")).json() == pending
                next_change = {**stale, "base": pending["revision"]}
                assert (
                    await client.post("services", json=next_change)
                ).status_code == 409
                assert len(calls) == 2
            observed.update(status="RUNNING", last_deployed_time_s=7.0)
            # A changed app and a failed management job cannot establish ownership.
            with monkeypatch.context() as patch:
                lookup = Jobs.get_job_info

                def failed(self, job):
                    info = lookup(self, job)
                    info.status.value = "FAILED"
                    return info

                patch.setattr(Jobs, "get_job_info", failed)
                unknown = (
                    (await client.post(path + "/refresh")).raise_for_status().json()
                )
                assert unknown["state"] == "unknown"
                assert (
                    await client.post(
                        "services", json={**stale, "base": unknown["revision"]}
                    )
                ).status_code == 409
            ready = (await client.post(path + "/refresh")).raise_for_status().json()
            assert ready["state"] == "ready"
            assert (
                await client.post(path + "/test", json={"features": [[1.5]]})
            ).is_success
            assert (
                await client.post("services", json={**stale, "base": ready["revision"]})
            ).status_code == 409
            history = (await client.get(path + "/history")).json()
            assert history[0]["state"] == "verified" and "features" not in str(history)

            def expired(*args):
                raise serving_api.RayJobNotFound("retention expired")

            monkeypatch.setattr(Jobs, "get_job_info", expired)
            assert (await client.post(path + "/refresh")).raise_for_status().json()[
                "state"
            ] == "verified"
            observed["last_deployed_time_s"] = 8.0
            stop = {
                "name": "alpha",
                "base": history[0]["revision"],
                "request_key": str(uuid4()),
                "target": "cpu",
                "stop": True,
            }
            assert (await client.post("services", json=stop)).status_code == 409
            assert len(calls) == (2 if missing else 1)
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    "request_body",
    [
        {"features": [[1], [2]]},
        {"inputs": [{"name": "x", "shape": [0, 1], "data": [1, 2]}]},
        {"raw": {"x": [1, 2]}, "preprocessing": {"mode": "raw", "raw_columns": ["x"]}},
    ],
)
def test_probe_matches_actual_batch_and_output_signature(request_body):
    from tributo_server.serving_api import _check_predictions
    from tributo_server.tributo_platform_worker.contracts import PlatformError

    from tributo.serving.schema import PredictRequest

    sample = PredictRequest.model_validate(request_body)
    fields = [
        {"dtype": "int64", "shape": ["N"]},
        {"dtype": "float32", "shape": ["N", 2]},
    ]
    _check_predictions(sample, [[0.2, 0.8], [0.3, 0.7]], fields)
    for invalid in (
        [[0.5, 0.5]],
        [[1], [0]],
        [[0, 1], [float("nan"), 0]],
        [["x", 1], [0, 0]],
    ):
        with pytest.raises(PlatformError):
            _check_predictions(sample, invalid, fields)
    _check_predictions(
        sample.model_copy(update={"return_probs": False}), [1, 0], fields
    )
