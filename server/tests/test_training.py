"""Check path passthrough and job result ownership without external services."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest
from tributo_server import (
    data_export,
    prediction_api,
    training_api,
    training_controller,
)
from tributo_server.app import create_app
from tributo_server.platform_probe import ProbeClient, RayJobNotFound
from tributo_server.prediction_api import PredictionResources
from tributo_server.run_store import RunStore
from tributo_server.training_controller import TrainingController, owns_job
from tributo_server.tributo_platform_worker import prediction, training
from tributo_server.tributo_platform_worker.contracts import (
    Deployment,
    PlatformError,
    RuntimeProfile,
)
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


def test_local_prediction_rejects_missing_runtime():
    with pytest.raises(PlatformError, match="local inference dependencies") as exc:
        prediction_api._check_local_dependencies("unknown-flavor")
    assert exc.value.status == 422


def test_prediction_actor_resources():
    assert PredictionResources().policy().concurrency == 1
    policy = PredictionResources(
        concurrency=3, num_cpus_per_actor=2, num_gpus_per_actor=0.5
    ).policy()
    assert (
        policy.concurrency,
        policy.num_cpus_per_actor,
        policy.num_gpus_per_actor,
    ) == (
        3,
        2,
        0.5,
    )
    for invalid in (
        {"concurrency": 0},
        {"num_gpus_per_actor": -1},
        {"ray_options": {"map_batches": None}},
        {"ray_options": {"map_batches": 1}},
        {"executor_id": "x"},
    ):
        with pytest.raises(ValueError):
            PredictionResources.model_validate(invalid)


def _prediction_execution():
    training_execution = _execution()
    identity = training_execution.model_dump(
        include={
            "project",
            "run_id",
            "attempt_id",
            "submission_id",
            "request_digest",
            "cluster_id",
            "profile",
        }
    )
    return prediction.PredictionExecution.model_validate(
        {
            **identity,
            "model_version": uuid4(),
            "bundle_id": "bundle-id",
            "request": {
                "model": {"kind": "bundle", "uri": "/demo/bundle"},
                "input": {
                    "engine": "tributo.ray_data",
                    "source": {"type": "parquet", "path": "/demo/test.parquet"},
                },
                "input_binding": {
                    "tensors": [{"tensor_name": "features", "columns": ["signal"]}]
                },
                "output_binding": {
                    "tensors": [
                        {
                            "tensor_name": "output",
                            "column": "score",
                            "semantic": "score",
                        }
                    ]
                },
                "result_sink": {"sink_id": "parquet-v1", "uri": "/demo/predictions"},
            },
        }
    )


@pytest.mark.parametrize("redirect", ["file", "directory"])
def test_shared_prediction_checks_nested_inputs(tmp_path, redirect):
    from tributo_server.tributo_platform_worker.contracts import PredictionStorage

    shared = tmp_path / "shared"
    nested = shared / "partition"
    nested.mkdir(parents=True)
    outside = tmp_path / "other"
    outside.mkdir()
    (outside / "part.parquet").touch()
    job = _prediction_execution()
    policy = PredictionStorage(
        root=str(tmp_path / "results"), read_roots=(str(shared), job.request.model.uri)
    )
    source = job.request.input.source.model_copy(update={"path": str(shared)})
    request = job.request.model_copy(
        update={"input": job.request.input.model_copy(update={"source": source})}
    )
    prediction.check_remote_input(request, policy)
    if redirect == "file":
        (nested / "part.parquet").symlink_to(outside / "part.parquet")
    else:
        (nested / "subdir").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="shared"):
        prediction.check_remote_input(request, policy)


def test_prediction_submits_through_existing_probe_client(monkeypatch):
    execution = _prediction_execution()
    monkeypatch.setattr(
        training_controller,
        "build_runtime_env",
        lambda **kwargs: {"env_vars": kwargs["env_vars"]},
    )
    client = Mock(spec=ProbeClient)
    client.submit_job.side_effect = TimeoutError("Ray submission timed out")
    client.get_job_status.return_value = None

    with pytest.raises(TimeoutError, match="Ray submission timed out"):
        TrainingController._submit(client, execution)

    client.get_job_status.assert_called_once_with(execution.submission_id)
    submitted = client.submit_job.call_args.kwargs
    assert submitted["submission_id"] == execution.submission_id
    assert submitted["metadata"]["tributo.request_digest"] == execution.request_digest
    assert submitted["runtime_env"]["env_vars"]["TRIBUTO_ATTEMPT_ID"] == str(
        execution.attempt_id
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
                "ray_options": {
                    "train": {"scaling_config": {"placement_strategy": "PACK"}}
                },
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
    assert config.ray_options["train"]["scaling_config"]["placement_strategy"] == "PACK"
    assert config.algorithm_config["output"]["bundle_uri"] == bundle_path
    assert config.algorithm_config["ray"]["storage_path"] == storage_path
    assert config.inputs["train"].ingestion.source.path == source_path


@pytest.mark.parametrize(
    "algorithm",
    [
        "xgboost",
        "lightgbm",
        "kmeans",
        "linear_regression",
        "logistic_regression",
        "random_forest",
        "pu",
        "dnn",
        "x_learner",
    ],
)
@pytest.mark.asyncio
async def test_studio_submits_catalog_fit_to_worker(monkeypatch, algorithm):
    profile = _profile()
    platform = SimpleNamespace(
        engine=None, project="ml", read=lambda *_: profile.model_dump()
    )
    monkeypatch.setattr(RunStore, "find_request", lambda *_: None)
    monkeypatch.setattr(
        training_api,
        "ProbeClient",
        lambda _: SimpleNamespace(cluster_id=lambda: "local"),
    )
    persisted = []

    def capture(_store, run_id, request_key, digest, request, attempt):
        persisted.append(TrainingExecution.model_validate(attempt.execution))
        return run_id

    monkeypatch.setattr(RunStore, "create", capture)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=create_app("test-token", store=platform, deployment=_deployment())
        ),
        base_url="http://localhost",
        headers={"Authorization": "Bearer test-token"},
    ) as api:
        detail = (
            (await api.get(f"/api/algorithms/{algorithm}")).raise_for_status().json()
        )
        spec = detail["training"]
        source = {"type": "parquet", "path": "/tmp/train.parquet"}
        entry = {
            "ingestion": {"engine": "tributo.ray_data", "source": source},
            "features": ["signal", "secondary"],
        }
        if algorithm != "kmeans":
            entry["label"] = "label"
        if algorithm == "x_learner":
            entry["features"].extend(["row_id", "treatment"])
        inputs = {role["name"]: entry for role in spec["roles"]}
        request = {
            "algorithm": algorithm,
            "request_key": "catalog",
            "profile_revision": str(profile.revision),
            "sdk_inputs": inputs,
            "config": detail["example"],
            "workers": spec["min_workers"],
            "cpus_per_worker": spec["min_cpus"],
        }
        if algorithm == "random_forest":
            request["ray_options"] = {
                "tasks": {"finalize": {"scheduling_strategy": "SPREAD"}}
            }
        if algorithm == "x_learner":
            request["ray_options"] = {"x_learner": {"pseudo": {"batch_size": 256}}}
        preflight = await api.post("/api/platform/runs/validate", json=request)
        assert preflight.json() == {"valid": True}
        assert not persisted
        response = await api.post("/api/platform/runs", json=request)
        assert response.status_code == 202, response.text
        (execution,) = persisted
        config = execution.sdk_config()
        assert config.algorithm == algorithm
        assert set(config.inputs) == set(inputs)
        if "ray_options" in request:
            assert config.ray_options == request["ray_options"]
        if algorithm == "random_forest":
            invalid = {
                **request,
                "ray_options": {"x_learner": {"pseudo": {"batch_size": 256}}},
            }
            response = await api.post("/api/platform/runs/validate", json=invalid)
            assert response.status_code == 422
            assert "require X-Learner" in response.text
        assert config.worker_count == (2 if algorithm in ("dnn", "pu") else 1)
        request["sdk_inputs"] = {"train": entry, "unknown": entry}
        assert (await api.post("/api/platform/runs", json=request)).status_code == 422
        assert len(persisted) == 1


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
@pytest.mark.parametrize("cursor", ["", "\x1b[A" * 11])
def test_completed_ray_job_preserves_attempt_on_result_failure(result, cursor):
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
        ""
        if result == "missing"
        else cursor + RECEIPT_PREFIX + receipt.model_dump_json()
    )
    store = Mock()
    controller = TrainingController(store, _deployment())
    claim = {"id": execution.attempt_id}
    controller._deliver(
        client, claim, execution, datetime(2000, 1, 1, tzinfo=UTC), None
    )
    args, values = store.complete_check.call_args
    assert args[0] == claim
    assert args[1] == ("succeeded" if result == "valid" else "result_unconfirmed")
    assert ("receipt" in values) == (result == "valid")
    store.retry.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", [True, False])
@pytest.mark.parametrize(
    "config",
    [
        {"model": {"password": "fake-review-value"}},
        {
            "output": {
                "bundle_uri": "s3://fixture/output?X-Amz-Signature=fake-review-value"
            }
        },
    ],
)
async def test_rejects_credentials_before_any_store_access(binding, config):
    platform = SimpleNamespace(engine=None, project="ml")
    inputs = (
        {"binding_revision": str(uuid4())}
        if binding
        else {
            "sdk_inputs": {
                "train": {
                    "ingestion": {
                        "engine": "tributo.ray_data",
                        "source": {"type": "parquet", "path": "/tmp/demo.parquet"},
                    },
                    "features": ["signal"],
                    "label": "label",
                },
            }
        }
    )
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
                "request_key": "review",
                "algorithm": "xgboost",
                "profile_revision": str(uuid4()),
                "workers": 1,
                "cpus_per_worker": 1,
                "config": config,
                **inputs,
            },
        )
    assert response.status_code == 422
    assert "fake-review-value" not in response.text


@pytest.mark.parametrize(
    ("error", "retained", "confirmed", "cancel", "recover"),
    [
        (RayJobNotFound, True, False, False, True),
        (RayJobNotFound, True, False, True, False),
        (RayJobNotFound, False, False, False, False),
        (RayJobNotFound, True, True, False, False),
        (TimeoutError, True, False, False, False),
    ],
)
def test_only_recovers_a_definitively_missing_unconfirmed_submission(
    monkeypatch, error, retained, confirmed, cancel, recover
):
    execution = _execution()
    deployment = _deployment()
    deployment.clusters["cpu"] = deployment.clusters["cpu"].model_copy(
        update={"retain_training_jobs": retained}
    )
    claim = {
        "id": execution.attempt_id,
        "state": "submitting",
        "submission_confirmed": confirmed,
        "cancel_requested_at": datetime.now(UTC) if cancel else None,
        "execution": execution.model_dump(mode="json"),
    }
    store = Mock()
    store.claim.return_value = claim
    store.reserve_recovery.return_value = True
    client = Mock()
    client.cluster_id.return_value = execution.cluster_id
    client.get_job_info.side_effect = error()
    monkeypatch.setattr(training_controller, "ProbeClient", lambda _: client)
    submitted = Mock()
    controller = TrainingController(store, deployment)
    monkeypatch.setattr(controller, "_submit", submitted)
    assert controller.check_one()
    if recover:
        submitted.assert_called_once_with(client, execution)
    else:
        submitted.assert_not_called()
    if cancel:
        store.reserve_recovery.assert_not_called()
        assert store.complete_check.call_args.args == (claim, "submitting")


def test_result_deadline_survives_ray_lookup_failure(monkeypatch):
    execution = _execution()
    store = Mock()
    claim = {
        "id": execution.attempt_id,
        "state": "confirming",
        "result_deadline": datetime.now(UTC) - timedelta(seconds=1),
        "execution": execution.model_dump(mode="json"),
    }
    store.claim.return_value = claim
    client = Mock()
    client.cluster_id.return_value = execution.cluster_id
    client.get_job_info.side_effect = RayJobNotFound()
    monkeypatch.setattr(training_controller, "ProbeClient", lambda _: client)
    assert TrainingController(store, _deployment()).check_one()
    assert store.complete_check.call_args.args == (claim, "result_unconfirmed")
    store.reserve_recovery.assert_not_called()


def test_worker_reports_missing_file_without_the_exception_payload(monkeypatch, capsys):
    execution = _execution()
    monkeypatch.setenv(training.REQUEST_ENV, execution.model_dump_json())
    monkeypatch.setenv("TRIBUTO_PLATFORM_CONFIG", _deployment().model_dump_json())
    monkeypatch.setenv("TRIBUTO_PLATFORM_INSTANCE", "first")
    monkeypatch.setenv("TRIBUTO_PLATFORM_ENVIRONMENT", "cpu")
    monkeypatch.setattr(
        training,
        "_train",
        Mock(side_effect=FileNotFoundError("credential=fixture-secret")),
    )
    assert training.main() == 1
    output = capsys.readouterr().out
    assert "fixture-secret" not in output
    payload = next(
        line.removeprefix(RECEIPT_PREFIX)
        for line in output.splitlines()
        if line.startswith(RECEIPT_PREFIX)
    )
    assert (
        TrainingReceipt.model_validate_json(payload).failure.diagnostic_code
        == "file_not_found"
    )


def _completed_prediction(monkeypatch, job):
    client = Mock()
    client.cluster_id.return_value = job.cluster_id
    client.get_job_logs.return_value = ""
    client.get_job_info.side_effect = lambda job: SimpleNamespace(
        job_id=job,
        status=SimpleNamespace(value="RUNNING" if job == "other" else "SUCCEEDED"),
    )
    monkeypatch.setattr(training_controller, "ProbeClient", lambda _: client)
    monkeypatch.setattr(training_controller, "owns_job", lambda *_: True)
    monkeypatch.setattr(
        prediction.PredictionExecution, "check_storage", lambda *_: None
    )
    receipt = prediction.PredictionReceipt(
        **job.model_dump(
            include={
                "run_id",
                "attempt_id",
                "submission_id",
                "request_digest",
                "model_version",
                "bundle_id",
            }
        ),
        status="succeeded",
    )
    monkeypatch.setattr(prediction, "read_prediction", lambda _: receipt)
    return client


@pytest.mark.parametrize(
    "available,requeued",
    [
        pytest.param(True, False, id="valid-receipt"),
        pytest.param(False, False, id="ray-missing"),
        pytest.param(True, True, id="storage-recovers-after-second-queue"),
        pytest.param(False, True, id="second-queue-preserves-remaining-time"),
    ],
)
def test_prediction_recheck_deadline_after_queue(
    tmp_path, monkeypatch, available, requeued
):
    from concurrent.futures import Future

    import sqlalchemy as sa
    from tributo_server.platform_store import PlatformStore, database_engine, migrate
    from tributo_server.run_store import RESULT_WINDOW, AttemptSpec

    job = _prediction_execution()
    client = _completed_prediction(monkeypatch, job)
    monkeypatch.setattr(
        prediction,
        "read_fragments",
        lambda *args, **kwargs: prediction.PredictionManifest(fragments=(), rows=0),
    )
    engine = database_engine("sqlite:///" + str(tmp_path / "runs.sqlite"))
    store = RunStore(PlatformStore(engine, job.project), kind="prediction")
    controller = TrainingController(store, _deployment())
    now = datetime.now(UTC) + timedelta(seconds=1)
    monkeypatch.setattr(
        store, "_clock", lambda delay=timedelta(): sa.literal(now + delay)
    )
    monkeypatch.setattr(
        training_controller, "datetime", SimpleNamespace(now=lambda tz: now)
    )
    try:
        migrate(engine)
        store.create(
            job.run_id,
            "prediction",
            job.request_digest,
            {"kind": "prediction"},
            AttemptSpec(job.attempt_id, job.submission_id, job.model_dump(mode="json")),
        )
        claim = store.claim(training_controller._LEASE)
        assert store.mark_confirming(claim)
        assert store.complete_check(claim, "result_unconfirmed")
        store.recheck_result(job.run_id)

        # Another scan holds the verifier for longer than the receipt window.
        busy = controller._active = Future()
        if not available and not requeued:
            client.get_job_info.side_effect = RayJobNotFound()
        assert controller.check_one()
        now += RESULT_WINDOW + timedelta(seconds=1)
        busy.set_result(None)
        remaining = RESULT_WINDOW
        if requeued:
            with monkeypatch.context() as delayed:
                delayed.setattr(prediction, "read_prediction", lambda _: None)
                assert controller.check_one()
                controller._active.result(timeout=5)
            elapsed = timedelta(seconds=30)
            now += elapsed
            remaining -= elapsed
            busy = controller._active = Future()
            assert controller.check_one()
            now += RESULT_WINDOW
            assert controller.check_one()
            now += RESULT_WINDOW
            busy.set_result(None)
            if not available:
                monkeypatch.setattr(prediction, "read_prediction", lambda _: None)
        assert controller.check_one()
        if available or requeued:
            controller._active.result(timeout=5)
        if not available:
            assert store.read(job.run_id)[1][0]["state"] == "confirming"
            now += remaining
            assert controller.check_one()
            if requeued:
                controller._active.result(timeout=5)
        [attempt] = store.read(job.run_id)[1]
        assert attempt["id"] == job.attempt_id
        assert attempt["state"] == ("succeeded" if available else "result_unconfirmed")
    finally:
        controller.close()
        engine.dispose()


def test_slow_prediction_verification_allows_submission_and_cancel(monkeypatch):
    from threading import Event

    started, release, finished = Event(), Event(), Event()
    slow = _prediction_execution()
    other = _execution().model_copy(update={"submission_id": "other"})
    store = Mock()
    store.mark_confirming.return_value = datetime.now(UTC) + timedelta(minutes=2)
    client = _completed_prediction(monkeypatch, slow)

    def scan(*args, progress):
        started.set()
        if not release.wait(5):
            raise TimeoutError
        progress()
        return prediction.PredictionManifest(fragments=(), rows=0)

    monkeypatch.setattr(prediction, "read_fragments", scan)

    def complete(claim, state, **kwargs):
        if claim["id"] == slow.attempt_id and state == "succeeded":
            finished.set()
        return True

    store.complete_check.side_effect = complete
    controller = TrainingController(store, _deployment())
    submit = Mock()
    monkeypatch.setattr(controller, "_submit", submit)

    def poll(job, state, cancel=False):
        store.claim.return_value = {
            "id": job.attempt_id,
            "execution": job.model_dump(mode="json"),
            "state": state,
            "cancel_requested_at": datetime.now(UTC) if cancel else None,
        }
        assert controller.check_one()

    try:
        poll(slow, "running")
        assert started.wait(2)
        waiting = _prediction_execution()
        poll(waiting, "running")
        assert store.complete_check.call_args.args[0]["id"] == waiting.attempt_id
        assert store.complete_check.call_args.args[1] == "confirming"
        assert store.mark_confirming.call_count == 1
        poll(other, "pending_submission")
        submit.assert_called_once_with(client, other)
        poll(other, "running", cancel=True)
        client.stop_job.assert_called_once_with("other")
        assert not finished.is_set()
        release.set()
        assert finished.wait(2)
    finally:
        release.set()
        controller.close()


def test_cancel_stops_only_the_owned_submission_and_waits_for_stop(monkeypatch):
    execution = _execution()
    client = Mock()
    info = SimpleNamespace(
        status=SimpleNamespace(value="RUNNING"),
        job_id="job",
        start_time=1,
        end_time=None,
    )
    client.get_job_info.return_value = info
    client.get_job_logs.return_value = (
        "TRIBUTO_EVENT 2026-01-01T00:00:00+00:00 INFO workers 2"
    )
    store = Mock()
    controller = TrainingController(store, _deployment())
    claim = {"state": "running", "cancel_requested_at": datetime.now(UTC)}
    monkeypatch.setattr(training_controller, "owns_job", lambda *_: False)
    controller._observe(client, claim, execution)
    client.stop_job.assert_not_called()
    monkeypatch.setattr(training_controller, "owns_job", lambda *_: True)
    controller._observe(client, claim, execution)
    client.stop_job.assert_called_once_with(execution.submission_id)
    assert store.complete_check.call_args.args[1] == "running"
    assert store.mark_submission_confirmed.call_args.args[1]["lines"][-1].endswith(
        "Workers · 2"
    )
    info.status.value = "STOPPED"
    controller._observe(client, claim, execution)
    assert store.complete_check.call_args.args[1] == "cancelled"
    client.stop_job.assert_called_once()


@pytest.mark.parametrize(
    "grid",
    [
        {"bad": [True]},
        {"bad": ["2"]},
        {"bad": []},
        {"x": [float("nan")]},
        {"x": list(range(129))},
    ],
)
def test_invalid_search_grids_fail_early(grid):
    from tributo_server.tributo_platform_worker.training import Search

    with pytest.raises(ValueError):
        Search(action="search", grid=grid)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("num_samples", 2),
        ("num_samples", -1),
        ("num_samples", True),
        ("max_concurrent_trials", 0),
        ("time_budget_s", None),
    ],
)
def test_studio_rejects_native_trial_budget_overrides(key, value):
    search = training.Search(
        action="search", grid={"x": list(range(128))}, time_budget_s=30
    )
    with pytest.raises(ValueError, match=key):
        training.check_studio_budget({"tune": {"tune_config": {key: value}}}, search)


def test_studio_rejects_preset_points_outside_trial_budget():
    search = training.Search(action="search", grid={"x": [1, 2]})
    with pytest.raises(ValueError, match="points_to_evaluate"):
        training.check_studio_budget(
            {"tune": {"search_alg": {"points_to_evaluate": [{}, {}]}}}, search
        )


def test_studio_accepts_identical_budget_and_other_native_fields():
    search = training.Search(
        action="fit", grid={"x": [1, 2]}, concurrency=2, time_budget_s=30
    )
    training.check_studio_budget(
        {
            "tune": {
                "search_alg": {"random_state": 7},
                "tune_config": {
                    "num_samples": 1,
                    "max_concurrent_trials": 2,
                    "time_budget_s": 30.0,
                    "reuse_actors": False,
                },
            }
        },
        search,
    )
    with pytest.raises(ValueError, match="num_samples"):
        training.check_studio_budget(
            {"tune": {"tune_config": {"num_samples": 2}}}, None
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("algorithm", "scope", "role", "message"),
    [
        ("kmeans", "actors", "coordinator", "Coordinator resources"),
        ("random_forest", "tasks", "finalize", "Task resources"),
        ("x_learner", "x_learner", "pseudo", "X-Learner resources"),
    ],
)
async def test_studio_rejects_managed_resources_before_store_access(
    algorithm, scope, role, message
):
    platform = SimpleNamespace(engine=None, project="ml")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=create_app("test-token", store=platform, deployment=_deployment())
        ),
        base_url="http://localhost",
        headers={"Authorization": "Bearer test-token"},
    ) as client:
        for key, value in (
            ("num_cpus", 2),
            ("num_gpus", 1),
            ("memory", 1024),
            ("resources", {"custom": 1}),
        ):
            response = await client.post(
                "/api/platform/runs/validate",
                json={
                    "request_key": role,
                    "algorithm": algorithm,
                    "profile_revision": str(uuid4()),
                    "workers": 1,
                    "cpus_per_worker": 1,
                    "config": {},
                    "ray_options": {scope: {role: {key: value}}},
                },
            )
            assert response.status_code == 422
            assert message in response.text


def test_selection_removes_tune_only_from_final_draft_and_export():
    train_options = {"train": {"scaling_config": {"placement_strategy": "PACK"}}}
    native = {**train_options, "tune": {"tune_config": {"reuse_actors": False}}}
    execution = _execution().model_dump(mode="json")
    execution.update(
        config={"model": {"max_depth": 2}},
        search={"action": "search", "grid": {"model.max_depth": [2, 3]}},
        ray_options=native,
        sdk_inputs={
            "train": {
                "ingestion": {
                    "engine": "ray",
                    "source": {"type": "parquet", "path": "/data/train"},
                },
                "features": ["x"],
                "label": "target",
            }
        },
    )
    row = {"execution": execution}
    pending = training_api._run_draft(row, {})
    assert json.loads(pending["ray_options_json"]) == native
    row["receipt"] = {"tuning": {"parameters": {"model.max_depth": 3}}}
    draft = training_api._run_draft(row, {})
    assert draft["search"] is None
    assert json.loads(draft["configuration_json"])["model"]["max_depth"] == 3
    assert json.loads(draft["ray_options_json"]) == train_options
    exported = data_export._config(row, "runs")
    assert exported["ray_options"] == train_options
    assert exported["algorithm_config"]["model"]["max_depth"] == 3
    assert "tune" in execution["ray_options"]


def test_unfinished_search_draft_preserves_large_integer_grid():

    grid = {"seed": [9007199254740992, 9007199254740993]}
    job = _execution().model_copy(
        update={
            "algorithm": "kmeans",
            "search": training.Search(action="search", grid=grid),
        }
    )
    draft = training_api._run_draft({"execution": job.model_dump(mode="json")}, {})
    assert json.loads(draft["search"]["grid_json"]) == grid


def test_standalone_receipt_requires_selected_trial_without_bundle(monkeypatch):
    from tributo_server.tributo_platform_worker.training import Search

    record = _execution().model_copy(
        update={"search": Search(action="search", grid={"model.max_depth": [2, 3]})}
    )
    store = Mock()
    controller = TrainingController(store, _deployment())
    receipt = TrainingReceipt(
        run_id=record.run_id,
        attempt_id=record.attempt_id,
        submission_id=record.submission_id,
        request_digest=record.request_digest,
        sdk_version="2.4.0.dev0",
        status="succeeded",
        tuning={
            "parameters": {"model.max_depth": 3},
            "objective_value": 0.1,
            "trials": [],
        },
    )
    monkeypatch.setattr(training_controller, "_receipt", lambda *_: receipt)
    controller._deliver(
        Mock(), {"id": record.attempt_id}, record, datetime.now(UTC), None
    )
    assert store.complete_check.call_args.args[1] == "result_unconfirmed"


@pytest.mark.parametrize("mode", ["min", "max"])
def test_search_receipt_requires_winner_in_resolved_grid(mode):
    from tributo_server.training_controller import _verify_search

    search = training.Search(
        action="search", grid={"p": [2, 3]}, metric="score", mode=mode
    )
    trials = [
        {"parameters": {"p": value}, "score": value / 10, "status": "completed"}
        for value in (2, 3)
    ]
    best = trials[0 if mode == "min" else 1]
    summary = {
        "metric": "score",
        "mode": mode,
        "parameters": best["parameters"],
        "objective_value": best["score"],
        "trials": trials,
    }
    _verify_search(search, summary)
    for changes in (
        {"metric": "other"},
        {"mode": "min" if mode == "max" else "max"},
        {"trials": [{**best, "status": "ineligible"}]},
        {"parameters": {"p": 4}, "trials": [{**best, "parameters": {"p": 4}}]},
        {"trials": [{**best, "score": float("inf")}]},
        {"parameters": trials[1 if mode == "min" else 0]["parameters"]},
    ):
        with pytest.raises(ValueError):
            _verify_search(search, {**summary, **changes})


@pytest.fixture
def doris_job(tmp_path):
    from tributo_server.tributo_platform_worker.contracts import DorisOutput

    output = DorisOutput(
        host="fe",
        database="demo",
        table="scores",
        user="writer",
        password_env="OUTPUT_PASSWORD",
        redirect_hosts=("be",),
    )
    deployment = _deployment()
    target = deployment.clusters["cpu"].model_copy(
        update={
            "dashboard": "http://localhost:8265",
            "doris_outputs": {"scores": output},
        }
    )
    deployment = deployment.model_copy(
        update={"clusters": {"cpu": target}, "prediction_output": tmp_path}
    )
    job = _prediction_execution()
    sink = output.request()
    request = job.request.model_copy(update={"result_sink": sink})
    job = job.model_copy(
        update={
            "request": request,
            "doris_output": "scores",
            "receipt_uri": deployment.result_uri(target, job.attempt_id),
        }
    )
    return prediction.PredictionExecution.model_validate_json(
        job.model_dump_json()
    ), deployment


def test_direct_doris_target_and_receipt_are_pinned(tmp_path, doris_job):
    from tributo.inference.contracts import ResultSinkReceipt

    job, deployment = doris_job
    target = deployment.clusters["cpu"]
    sink = job.request.result_sink
    job.check_storage(deployment)
    assert job.output == tmp_path / str(job.attempt_id)
    assert sink.target == "doris://fe:8030/demo/scores"
    assert sink.runtime_options["credential_ref"] == "env://OUTPUT_PASSWORD"
    receipt = prediction.PredictionReceipt(
        **job.model_dump(
            include={
                "run_id",
                "attempt_id",
                "submission_id",
                "request_digest",
                "model_version",
                "bundle_id",
            }
        ),
        status="succeeded",
        sink=ResultSinkReceipt(
            sink_id=sink.sink_id,
            result_id="1" * 64,
            uri=sink.target,
            rows_written=2,
            metadata={
                "target_kind": "doris",
                "binding_id": "tributo.ray.doris",
                "committed": "true",
            },
        ),
    )
    assert job.direct_result(receipt).rows_written == 2
    for invalid in (
        {"uri": sink.target + "2"},
        {"metadata": {}},
        {"sink_id": "parquet-v1"},
    ):
        with pytest.raises(ValueError):
            job.direct_result(
                receipt.model_copy(
                    update={"sink": receipt.sink.model_copy(update=invalid)}
                )
            )
    with pytest.raises(ValueError):
        job.model_copy(update={"receipt_uri": str(tmp_path)}).check_storage(deployment)
    with pytest.raises(ValueError):
        job.model_copy(update={"doris_output": None}).check_storage(deployment)
    target.doris_outputs.clear()
    with pytest.raises(ValueError):
        job.check_storage(deployment)


def test_direct_doris_rejects_vectors_before_submission():
    binding = _prediction_execution().request.output_binding
    for width in (1, 2):
        with pytest.raises(PlatformError, match="scalar"):
            prediction_api.validate_direct_outputs(
                binding, {"output_fields": [{"name": "output", "shape": [None, width]}]}
            )
    squeezed = binding.model_copy(
        update={
            "tensors": (
                binding.tensors[0].model_copy(update={"squeeze_singleton": True}),
            )
        }
    )
    prediction_api.validate_direct_outputs(
        squeezed, {"output_fields": [{"name": "output", "shape": [None, 1]}]}
    )
    with pytest.raises(PlatformError, match="scalar"):
        prediction_api.validate_direct_outputs(
            squeezed, {"output_fields": [{"name": "output", "shape": [None, 2]}]}
        )


@pytest.mark.parametrize(
    ("direct", "error"),
    [
        pytest.param(True, RayJobNotFound, id="doris-missing"),
        pytest.param(True, TimeoutError, id="doris-timeout"),
        pytest.param(False, TimeoutError, id="parquet-timeout"),
    ],
)
def test_unconfirmed_prediction_submission(monkeypatch, doris_job, direct, error):
    job, deployment = doris_job
    if not direct:
        job = _prediction_execution()
    deployment.clusters["cpu"] = deployment.clusters["cpu"].model_copy(
        update={"retain_training_jobs": True}
    )
    store = Mock()
    store.claim.return_value = {
        "id": job.attempt_id,
        "state": "submitting",
        "submission_confirmed": False,
        "cancel_requested_at": None,
        "execution": job.model_dump(mode="json"),
    }
    client = Mock()
    client.cluster_id.return_value = job.cluster_id
    client.get_job_info.side_effect = error()
    monkeypatch.setattr(training_controller, "ProbeClient", lambda _: client)
    controller = TrainingController(store, deployment)
    try:
        assert controller.check_one()
        store.reserve_recovery.assert_not_called()
        assert store.complete_check.call_args.args[1] == "submitting"
        diagnostic = store.complete_check.call_args.kwargs["diagnostic"]
        if direct:
            assert diagnostic == prediction.DIRECT_WRITE_WARNING
        else:
            assert "Verification pending" in diagnostic
    finally:
        controller.close()


@pytest.mark.parametrize("phase", ["acquisition", "materialization"])
def test_direct_write_failure_never_falls_back(monkeypatch, doris_job, phase):
    job, deployment = doris_job
    monkeypatch.setenv(prediction.REQUEST_ENV, job.model_dump_json())
    monkeypatch.setenv("TRIBUTO_PLATFORM_CONFIG", deployment.model_dump_json())
    monkeypatch.setenv("TRIBUTO_PLATFORM_INSTANCE", job.profile.instance)
    monkeypatch.setenv("TRIBUTO_PLATFORM_ENVIRONMENT", job.profile.environment)
    monkeypatch.setattr(prediction.ray, "init", Mock())
    monkeypatch.setattr(prediction, "validate_direct_table", Mock())
    plan = SimpleNamespace(
        run_id=str(job.run_id),
        attempt_id=str(job.attempt_id),
        submission_id=job.submission_id,
    )
    monkeypatch.setattr(prediction, "resolve_inference", lambda _: plan)
    execute = Mock(
        return_value=SimpleNamespace(
            status="failed",
            bundle_id=job.bundle_id,
            manifest_sha256=None,
            plan_digest="a" * 64,
            sink_receipt=None,
            failure=SimpleNamespace(
                phase=phase,
                error_type="DorisAmbiguousWriteError"
                if phase == "materialization"
                else "IngestionError",
            ),
        )
    )
    monkeypatch.setattr(prediction, "run_resolved_inference", execute)
    monkeypatch.setattr(
        prediction, "deliver", lambda *_: pytest.fail("unexpected SQL fallback")
    )
    assert prediction.main() == 1
    execute.assert_called_once_with(plan)
    receipt = prediction.read_prediction(job)
    assert receipt.status == "failed" and receipt.sink is None
    if phase == "materialization":
        assert "Check the table" in receipt.diagnostic
    else:
        assert "acquisition" in receipt.diagnostic


def test_doris_load_requires_credentials_and_ordered_columns(monkeypatch, doris_job):
    from unittest.mock import MagicMock

    from tributo_server.tributo_platform_worker import destinations

    job, deployment = doris_job
    target = deployment.clusters["cpu"].doris_outputs["scores"]
    with pytest.raises(ValueError, match="dedicated password"):
        type(target).model_validate(
            {**target.model_dump(), "password_env": "TRIBUTO_DORIS_PASSWORD"}
        )
    monkeypatch.delenv(target.password_env, raising=False)
    with pytest.raises(ValueError, match="credentials"):
        destinations.validate_direct_table(target, job.request)
    db = MagicMock()
    cursor = db.__enter__.return_value.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = None
    cursor.description = [("score",), ("signal",)]
    monkeypatch.setattr(destinations, "_database", lambda _: db)
    request = job.request.model_copy(
        update={
            "output_binding": job.request.output_binding.model_copy(
                update={"preserve_features": True}
            )
        }
    )
    with pytest.raises(ValueError, match="order"):
        destinations.validate_direct_table(target, request)
    cursor.description.reverse()
    destinations.validate_direct_table(target, request)
