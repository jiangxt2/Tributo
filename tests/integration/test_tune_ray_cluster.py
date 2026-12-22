"""Docker Ray cluster Gate for Tune trial correctness."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from sysconfig import get_path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner
from ray.job_submission import JobStatus, JobSubmissionClient

from tests.integration.test_training_tuning_workflow import _execution_config
from tributo._common import DEFAULT_DASHBOARD_URL
from tributo.algorithms import build_algorithm_dispatcher
from tributo.cli import _algorithm_execution_inputs, main
from tributo.config import AlgorithmExecutionConfig
from tributo.exporting.runtime import BundleModelLoader
from tributo.training import submit_training_job, wait_for_job

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def _result_from_logs(logs: str) -> dict[str, Any]:
    for line in logs.splitlines():
        if line.startswith("RESULT: "):
            result: dict[str, Any] = json.loads(line.removeprefix("RESULT: "))
            return result
    raise AssertionError(f"RESULT line not found in Ray Job logs:\n{logs}")


def _run_tune_job(job: str, *, train_v2: bool = False) -> dict[str, Any]:
    """Submit the Tune Gate through Ray Jobs and return its result payload."""
    if os.environ.get("TRIBUTO_DOCKER_TUNE_IT") != "1":
        pytest.fail("Tune IT must run inside its isolated Docker Ray project")
    project_root = Path(__file__).parents[2]
    dashboard_url = os.environ.get("TRIBUTO_RAY_DASHBOARD_URL", DEFAULT_DASHBOARD_URL)
    run_id = f"tune-trial-correctness-{uuid.uuid4().hex}"
    python = os.environ.get("TRIBUTO_IT_PYTHON", "/opt/tributo/.venv/bin/python")
    job_id = submit_training_job(
        f"{python} tests/integration/jobs/{job}",
        dashboard_url=dashboard_url,
        project_root=project_root,
        run_id=run_id,
        env_vars={
            "PYTHONPATH": get_path("purelib"),
            "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0",
            # The intermediate-report Gate reads Tune's CSV result history.
            "TUNE_DISABLE_AUTO_CALLBACK_LOGGERS": "0" if train_v2 else "1",
            **({"RAY_TRAIN_V2_ENABLED": "1"} if train_v2 else {}),
        },
    )
    result = wait_for_job(
        JobSubmissionClient(dashboard_url),
        job_id,
        timeout=900,
        poll_interval=2,
    )
    assert result["status"] == JobStatus.SUCCEEDED, result["logs"]
    return _result_from_logs(result["logs"])


def test_intermediate_reports_allow_asha_to_stop_a_trial() -> None:
    payload = _run_tune_job("portable_tune_intermediate_job.py", train_v2=True)
    assert max(payload["histories"]["0.1"]) == 8
    assert max(payload["histories"]["1.0"]) < 8
    assert max(payload["worker_rounds"]["1.0"]) < 8
    assert payload["nodes"] >= 4


def test_native_tune_runs_real_fit_only_trials() -> None:
    payload = _run_tune_job("portable_tune_native_job.py", train_v2=True)
    assert payload == {"trials": 2, "bundles": 0}


def test_cli_tuned_training_publishes_bundle_through_ray_jobs() -> None:
    assert os.environ.get("TRIBUTO_DOCKER_TUNE_IT") == "1"
    dashboard_url = os.environ.get("TRIBUTO_RAY_DASHBOARD_URL", DEFAULT_DASHBOARD_URL)
    root = Path("/workspace/tributo-work") / f"automatic-tuning-{uuid.uuid4().hex}"
    root.mkdir()
    raw = _execution_config(root, "cluster", worker_count=2)
    # Each worker consumes a full worker node. A third node hosts the Tune driver.
    raw["resources_per_worker"] = {"num_cpus": 2}
    config_dir = root / "request"
    config_dir.mkdir()
    config_path = config_dir / "execution.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")

    result = CliRunner().invoke(
        main,
        ["algo", "run", "--master", dashboard_url, "--config", str(config_path)],
    )
    assert result.exit_code == 0, result.output
    assert "Algorithm Job submitted:" in result.stdout
    _, separator, json_result = result.stdout.rpartition("\n{\n")
    assert separator, result.stdout
    payload, _ = json.JSONDecoder().raw_decode("{" + json_result)
    assert payload["status"] == "succeeded"
    receipt = payload["execution_receipt"]
    assert receipt["execution_profile"] == "cluster"
    assert receipt["requested_worker_count"] == 2
    assert receipt["cross_node"] and not receipt["runtime_owned"]

    reports = [
        json.loads(path.read_text().splitlines()[-1])
        for path in (root / "checkpoints" / "tuning").glob("*/*/result.json")
    ]
    assert {report["config"]["model.max_depth"] for report in reports} == {2, 3}
    winner = min(reports, key=lambda report: report["validation-logloss"])
    summary = payload["tuning"]
    assert summary["parameters"] == winner["config"]
    assert summary["objective_value"] == winner["validation-logloss"]
    assert summary["trial_id"] == winner["trial_id"]

    del raw["tuning"]
    raw["algorithm_config"]["model"]["max_depth"] = winner["config"]["model.max_depth"]
    request, _, resolution = _algorithm_execution_inputs(
        AlgorithmExecutionConfig.model_validate(raw)
    )
    assert (
        payload["plan_id"]
        == build_algorithm_dispatcher().plan(request, resolution).plan_id
    )

    outputs = payload["outputs"]
    assert len(list((root / "bundles").glob("*/manifest.json"))) == 1
    with BundleModelLoader().open(
        outputs["bundle_uri"], expected_manifest_sha256=outputs["manifest_sha256"]
    ) as bundle:
        assert bundle.bundle_id == outputs["bundle_id"]
        (name,) = bundle.model.input_names
        predictions = bundle.predict({name: np.ones((2, 2), dtype=np.float32)})
        assert predictions and all(len(value) == 2 for value in predictions.values())
