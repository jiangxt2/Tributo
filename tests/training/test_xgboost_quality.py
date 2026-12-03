"""Run the installed XGBoost training and batch-quality gate through Ray Jobs."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pytest
from ray.job_submission import JobStatus, JobSubmissionClient

from tests.support.core_wheel import core_wheel_runtime_env
from tests.support.xgboost_quality import assert_quality
from tributo._common import DEFAULT_DASHBOARD_URL
from tributo.training import wait_for_job

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_xgboost_training_and_persisted_predictions_preserve_quality() -> None:
    if os.environ.get("TRIBUTO_DOCKER_XGBOOST_QUALITY") != "1":
        pytest.fail("XGBoost quality gate requires its owned Docker Ray cluster")
    wheel = Path(os.environ["TRIBUTO_CORE_WHEEL"])
    assert wheel.is_file() and wheel.suffix == ".whl"
    result_path = Path(os.environ["TRIBUTO_XGBOOST_QUALITY_RESULT"])
    assert not result_path.exists(), "quality result must belong to this run"
    log_path = Path(os.environ["TRIBUTO_XGBOOST_QUALITY_LOG"])
    client = JobSubmissionClient(DEFAULT_DASHBOARD_URL)
    run_id = f"xgboost-quality-{uuid.uuid4().hex}"
    runtime_env = core_wheel_runtime_env(
        wheel,
        env_vars={
            "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0",
            "RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO": "0",
            "TRIBUTO_RUN_ID": run_id,
            "TRIBUTO_XGBOOST_QUALITY_RESULT": str(result_path),
        },
    )
    job_id = client.submit_job(
        entrypoint="python tests/training/jobs/xgboost_quality_job.py",
        runtime_env=runtime_env,
        submission_id=run_id,
    )
    try:
        result = wait_for_job(client, job_id, timeout=900)
    finally:
        try:
            status = client.get_job_status(job_id)
            if status not in {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.STOPPED}:
                client.stop_job(job_id)
                wait_for_job(client, job_id, timeout=120)
        finally:
            logs = client.get_job_logs(job_id)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(f"job_id={job_id}\n{logs}\n", encoding="utf-8")
    assert result["status"] == JobStatus.SUCCEEDED, (
        f"{client.get_job_info(job_id).message}\n{logs}"
    )
    evidence = json.loads(result_path.read_text(encoding="utf-8"))
    assert evidence["status"] == "succeeded"
    assert evidence["cluster_nodes"] >= 2
    assert evidence["worker_count"] == 2
    assert {worker["rank"] for worker in evidence["workers"]} == {0, 1}
    assert set(evidence["predictions"]) == {"inference", "native"}
    assert evidence["data"]["training_input_blocks"] == {"train": 4, "validation": 4}
    assert_quality(evidence["reference_metrics"])
    expected_rows = evidence["data"]["split_rows"]["test"]
    for prediction in evidence["predictions"].values():
        assert prediction["sample_count"] == prediction["unique_ids"] == expected_rows
        assert_quality(prediction["metrics"])
    assert (
        evidence["core_wheel_sha256"]
        == runtime_env["env_vars"]["TRIBUTO_CORE_WHEEL_SHA256"]
    )
    print("XGBOOST_QUALITY_RESULT: " + json.dumps(evidence), flush=True)
