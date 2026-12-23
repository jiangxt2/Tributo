"""Check path passthrough and job result ownership without external services."""

from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest
from tributo_server import training_api
from tributo_server.app import create_app
from tributo_server.run_store import RunStore
from tributo_server.training_controller import TrainingController, owns_job
from tributo_server.tributo_platform_worker.contracts import Deployment, RuntimeProfile
from tributo_server.tributo_platform_worker.training import (
    RECEIPT_PREFIX,
    TrainingExecution,
    TrainingReceipt,
)


def _deployment():
    return Deployment.model_validate(
        {
            "project": "ml",
            "sources": {},
            "clusters": {
                "cpu": {
                    "dashboard": "http://ray:8265",
                    "instance": "first",
                    "environment": "cpu",
                }
            },
        }
    )


def _profile():
    return RuntimeProfile(
        id=uuid4(),
        revision=uuid4(),
        name="CPU",
        target="cpu",
        instance="first",
        environment="cpu",
    )


def _execution():
    return TrainingExecution(
        project="ml",
        run_id=uuid4(),
        attempt_id=uuid4(),
        submission_id="test-submission",
        request_digest="a" * 64,
        cluster_id="cluster-instance",
        profile=_profile(),
        algorithm="xgboost",
        config={},
        workers=1,
        cpus_per_worker=1,
    )


@pytest.mark.parametrize(
    ("source_path", "bundle_path", "storage_path"),
    [
        ("/demo/data.parquet", "/demo/bundle", "/demo/ray"),
        ("s3://fixture/input.parquet", "s3://fixture/model", "s3://fixture/checkpoint"),
    ],
)
@pytest.mark.asyncio
async def test_training_api_passes_sdk_paths_without_rewriting(
    monkeypatch, source_path, bundle_path, storage_path
):
    profile = _profile()
    platform = SimpleNamespace(
        engine=None, project="ml", read=lambda *_: profile.model_dump()
    )
    monkeypatch.setattr(RunStore, "find_request", lambda *_: None)
    monkeypatch.setattr(
        training_api,
        "ProbeClient",
        lambda _url: SimpleNamespace(cluster_id=lambda: "cluster-1"),
    )
    persisted = []

    def create(_store, run_id, request_key, digest, request, attempt):
        persisted.append(TrainingExecution.model_validate(attempt.execution))
        assert request["config"]["output"]["bundle_uri"] == bundle_path
        return run_id

    monkeypatch.setattr(RunStore, "create", create)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=create_app("test-token", store=platform, deployment=_deployment())
        ),
        base_url="http://localhost",
        headers={"Authorization": "Bearer test-token"},
    ) as api:
        response = await api.post(
            "/api/platform/runs",
            json={
                "request_key": "demo",
                "algorithm": "xgboost",
                "profile_revision": str(profile.revision),
                "sdk_inputs": {
                    "train": {
                        "ingestion": {
                            "engine": "tributo.ray_data",
                            "source": {"type": "parquet", "path": source_path},
                        },
                        "features": ["signal"],
                        "label": "label",
                    }
                },
                "config": {
                    "data": {"label_col": "label"},
                    "training": {"num_rounds": 2},
                    "output": {"bundle_uri": bundle_path},
                    "ray": {"storage_path": storage_path},
                },
                "workers": 1,
                "cpus_per_worker": 1,
            },
        )
    assert response.status_code == 202, response.text
    (execution,) = persisted
    config = execution.sdk_config()
    assert config.algorithm_config["output"]["bundle_uri"] == bundle_path
    assert config.algorithm_config["ray"]["storage_path"] == storage_path
    assert config.inputs["train"].ingestion.source.path == source_path


def test_recovery_rejects_another_cluster_or_request():
    execution = _execution()
    client = SimpleNamespace(cluster_id=lambda: execution.cluster_id)
    info = SimpleNamespace(
        submission_id=execution.submission_id,
        metadata={
            "tributo.run_id": str(execution.run_id),
            "tributo.attempt_id": str(execution.attempt_id),
            "tributo.request_digest": execution.request_digest,
        },
    )
    assert owns_job(client, execution, info)
    assert not owns_job(
        SimpleNamespace(cluster_id=lambda: "replacement"), execution, info
    )
    info.metadata["tributo.request_digest"] = "b" * 64
    assert not owns_job(client, execution, info)


@pytest.mark.parametrize("result", ["missing", "wrong_attempt", "valid"])
def test_completed_ray_job_preserves_attempt_on_result_failure(result):
    execution = _execution()
    receipt = TrainingReceipt(
        run_id=execution.run_id,
        attempt_id=execution.attempt_id if result == "valid" else uuid4(),
        submission_id=execution.submission_id,
        request_digest=execution.request_digest,
        sdk_version="2.4.0.dev0",
        status="succeeded",
        execution_id="sdk-run",
        plan_id="sdk-plan",
        execution_receipt={"run_id": "sdk-run", "plan_id": "sdk-plan"},
        bundle={
            "canonical_uri": "/demo/model/bundle-id",
            "bundle_id": "bundle-id",
            "manifest_sha256": "a" * 64,
        },
    )
    client = Mock()
    client.get_job_logs.return_value = (
        "" if result == "missing" else RECEIPT_PREFIX + receipt.model_dump_json()
    )
    store = Mock()
    controller = TrainingController(store, _deployment())
    claim = {"id": execution.attempt_id}
    controller._deliver(client, claim, execution, 0, None)
    args, values = store.complete_check.call_args
    assert args[0] == claim
    assert args[1] == ("succeeded" if result == "valid" else "result_unconfirmed")
    assert ("receipt" in values) == (result == "valid")
    store.retry.assert_not_called()
