"""Exercise lost submission responses and Controller restart on real Ray Jobs."""

import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest
from ray.cluster_utils import Cluster
from tributo_server.platform_probe import ProbeClient, RayJobNotFound
from tributo_server.platform_store import PlatformStore, migrate, postgres_engine
from tributo_server.run_store import AttemptSpec, RunStore
from tributo_server.training_controller import TrainingController
from tributo_server.tributo_platform_worker.contracts import (
    Deployment,
    PlatformError,
    RuntimeProfile,
)
from tributo_server.tributo_platform_worker.training import TrainingExecution


@pytest.mark.parametrize(
    "scenario", ["before_acceptance", "after_acceptance", "cancel_in_flight"]
)
def test_lost_ray_submission_response_recovers_original_job(monkeypatch, scenario):
    url = os.environ["TRIBUTO_TEST_PLATFORM_POSTGRES"]
    ray_dir = os.environ["TRIBUTO_TEST_RAY_TMPDIR"]
    monkeypatch.setenv("RAY_TMPDIR", ray_dir)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    cluster = Cluster(shutdown_at_exit=False)
    engine = postgres_engine(url)
    restarted_engine = postgres_engine(url)
    project = f"recovery_{uuid4().hex}"
    try:
        cluster.add_node(
            num_cpus=2,
            include_dashboard=True,
            dashboard_port=0,
            dashboard_host="127.0.0.1",
            node_ip_address="127.0.0.1",
            temp_dir=str(Path(ray_dir) / "ray"),
        )
        migrate(engine)
        dashboard = f"http://{cluster.webui_url}"
        client = ProbeClient(dashboard)
        deployment = Deployment.model_validate(
            {
                "project": project,
                "sources": {},
                "clusters": {
                    "cpu": {
                        "dashboard": dashboard,
                        "instance": "recovery",
                        "environment": "test",
                        "retain_training_jobs": True,
                    }
                },
            }
        )
        run_id, attempt_id = uuid4(), uuid4()
        execution = TrainingExecution(
            project=project,
            run_id=run_id,
            attempt_id=attempt_id,
            submission_id=f"tributo-recovery-{attempt_id.hex}",
            request_digest="a" * 64,
            cluster_id=client.cluster_id(),
            profile=RuntimeProfile(
                id=uuid4(),
                revision=uuid4(),
                name="CPU",
                target="cpu",
                instance="recovery",
                environment="test",
            ),
            algorithm="xgboost",
            config={},
            inputs={},
            workers=1,
            cpus_per_worker=1,
        )
        store = RunStore(PlatformStore(engine, project))
        store.create(
            run_id,
            "recovery",
            execution.request_digest,
            {"version": 1},
            AttemptSpec(
                attempt_id, execution.submission_id, execution.model_dump(mode="json")
            ),
        )
        submitted = []
        first = True

        def register_job(ray_client, attempt):
            submitted.append(attempt.submission_id)
            ray_client.submit_job(
                entrypoint="python -c 'import time; time.sleep(90)'",
                submission_id=attempt.submission_id,
                metadata={
                    "tributo.run_id": str(attempt.run_id),
                    "tributo.attempt_id": str(attempt.attempt_id),
                    "tributo.request_digest": attempt.request_digest,
                },
            )

        def lose_response(ray_client, attempt):
            nonlocal first
            lose_acknowledgement = first
            first = False
            if lose_acknowledgement and scenario != "after_acceptance":
                raise TimeoutError(
                    "Test interruption before Ray registered the request."
                )
            register_job(ray_client, attempt)
            if lose_acknowledgement:
                raise TimeoutError("Test fault after Ray accepted the request.")

        monkeypatch.setattr(
            TrainingController, "_preflight", staticmethod(lambda *_: True)
        )
        monkeypatch.setattr(TrainingController, "_submit", staticmethod(lose_response))
        assert TrainingController(store, deployment).check_one()
        assert store.read(run_id)[1][0]["state"] == "submitting"
        restarted = RunStore(PlatformStore(restarted_engine, project))
        controller = TrainingController(restarted, deployment)
        deadline = time.monotonic() + 40

        def wait_state(states):
            while time.monotonic() < deadline:
                controller.check_one()
                current = restarted.read(run_id)[1][0]
                if current["state"] in states:
                    return current
                time.sleep(0.25)
            pytest.fail(f"Ray job did not reach {states}.")

        if scenario == "cancel_in_flight":
            restarted.cancel(run_id)
            with pytest.raises(RayJobNotFound):
                client.get_job_info(execution.submission_id)
            assert controller.check_one()
            waiting = restarted.read(run_id)[1][0]
            assert waiting["state"] == "submitting"
            assert waiting["cancel_requested_at"] is not None
            assert submitted == []
            with pytest.raises(PlatformError, match="Only a failed or cancelled run"):
                restarted.retry(run_id, AttemptSpec(uuid4(), "retry", {}))
            # Complete the original POST after the Controller observed the 404.
            register_job(client, execution)
        else:
            recovered = wait_state({"running"})
            assert recovered["id"] == attempt_id
            assert recovered["submission_id"] == execution.submission_id
            restarted.cancel(run_id)
        assert submitted == [execution.submission_id]
        assert (
            sum(
                job.submission_id == execution.submission_id
                for job in client.list_jobs()
            )
            == 1
        )
        cancelled = wait_state({"cancelled"})
        assert cancelled["id"] == attempt_id
        assert client.get_job_status(execution.submission_id).value == "STOPPED"
    finally:
        engine.dispose()
        restarted_engine.dispose()
        cluster.shutdown()
