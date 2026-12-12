"""Run the installed XGBoost training and batch-quality gate through Ray Jobs."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from click.testing import CliRunner
from ray.job_submission import JobStatus, JobSubmissionClient

from tests.support.core_wheel import core_wheel_runtime_env
from tests.support.xgboost_quality import FEATURE_NAMES, assert_quality
from tributo._common import DEFAULT_DASHBOARD_URL
from tributo.cli import main
from tributo.training import wait_for_job

pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.mark.parametrize("case", ["typed-empty", "unknown-schema"])
def test_empty_training_input_reaches_ray_job_logs(case: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if os.environ.get("TRIBUTO_DOCKER_XGBOOST_QUALITY") != "1":
        pytest.fail(
            "XGBoost empty-input regression requires its owned Docker Ray cluster"
        )
    wheel = Path(os.environ["TRIBUTO_CORE_WHEEL"])
    shared = Path(os.environ["TRIBUTO_XGBOOST_QUALITY_RESULT"]).parent
    client = JobSubmissionClient(DEFAULT_DASHBOARD_URL)
    with TemporaryDirectory(prefix="xgboost-cli-failure-", dir=shared) as temporary:
        root = Path(temporary)
        runtime_env = core_wheel_runtime_env(
            wheel, env_vars={"RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0"}
        )
        runtime_env["working_dir"] = str(root)
        data_path = root / "training.parquet"
        pq.write_table(
            pa.table(
                {"feature": [1.0, 2.0], "label": [0, 1], "month": [202607, 202607]}
            ),
            data_path,
        )
        steps = [{"type": "filter_eq", "column": "month", "value": 202608}]
        if case == "unknown-schema":
            steps.append({"type": "fill_null", "column": "feature", "value": 0.0})
        (root / "execution.json").write_text(
            json.dumps(
                {
                    "algorithm": "xgboost",
                    "profile": "cluster",
                    "worker_count": 2,
                    "input": {
                        "ingestion": {
                            "source": {"type": "parquet", "path": str(data_path)},
                            "engine": "ray",
                            "transforms": {"steps": steps},
                        },
                        "features": ["feature"],
                        "label": "label",
                    },
                    "algorithm_config": {
                        "data": {"label_col": "label"},
                        "model": {"objective": "binary:logistic"},
                        "training": {"num_rounds": 1},
                        "ray": {"storage_path": str(root / "checkpoints")},
                        "output": {"bundle_uri": str(root / "bundle")},
                    },
                }
            ),
            encoding="utf-8",
        )
        job_id = client.submit_job(
            entrypoint="python -m tributo.cli algo run --config execution.json",
            runtime_env=runtime_env,
        )
        result = wait_for_job(client, job_id, timeout=90, poll_interval=1)
        assert result["status"] == JobStatus.FAILED, result["logs"]
        logs = CliRunner().invoke(
            main,
            ["logs", "--address", DEFAULT_DASHBOARD_URL, job_id],
        )
        assert logs.exit_code == 0, logs.output
        assert (
            "EmptyTrainingInputError: XGBoost train input has 0 rows for 2 workers"
            in logs.stdout
        )
        assert "XGBoost train schema is unavailable" not in logs.stdout


@pytest.fixture
def quality_app() -> Iterator[Path]:
    """Stage only the job and its helpers on the shared Ray volume."""
    if os.environ.get("TRIBUTO_DOCKER_XGBOOST_QUALITY") != "1":
        pytest.fail("XGBoost quality gate requires its owned Docker Ray cluster")
    shared = Path(os.environ["TRIBUTO_XGBOOST_QUALITY_RESULT"]).parent
    with TemporaryDirectory(prefix="quality-app-", dir=shared) as directory:
        app = Path(directory)
        support = app / "tests" / "support"
        support.mkdir(parents=True)
        tests = Path(__file__).resolve().parents[1]
        shutil.copy(tests / "__init__.py", app / "tests")
        for name in ("__init__.py", "core_wheel.py", "xgboost_quality.py"):
            shutil.copy(tests / "support" / name, support)
        shutil.copy(tests / "training/jobs/xgboost_quality_job.py", app)
        yield app


def test_xgboost_training_and_persisted_predictions_preserve_quality(
    quality_app: Path,
) -> None:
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
            "RAY_TRAIN_V2_ENABLED": "0",
            "TRIBUTO_RUN_ID": run_id,
            "TRIBUTO_XGBOOST_QUALITY_RESULT": str(result_path),
        },
    )
    # Ray appends the cluster's source PYTHONPATH when using working_dir.
    job_id = client.submit_job(
        entrypoint=f"cd {shlex.quote(str(quality_app))} && python xgboost_quality_job.py",
        runtime_env={"env_vars": runtime_env["env_vars"]},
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
    normal, train_empty, validation_empty, tune_empty = logs.split(
        "XGBOOST_EMPTY_SHARD_PHASE:"
    )
    for phase, recovered in (
        (normal, ()),
        (train_empty, ("train",)),
        (validation_empty, ("validation",)),
        (tune_empty, ("train", "validation")),
    ):
        for role in ("train", "validation"):
            message = f"Repartitioning XGBoost {role} rows after an empty worker shard"
            assert phase.count(message) == int(role in recovered), phase
    evidence = json.loads(result_path.read_text(encoding="utf-8"))
    assert evidence["status"] == "succeeded"
    assert evidence["cluster_nodes"] >= 2
    assert evidence["worker_count"] == 2
    assert {worker["rank"] for worker in evidence["workers"]} == {0, 1}
    digest = runtime_env["env_vars"]["TRIBUTO_CORE_WHEEL_SHA256"]
    assert evidence["core_wheel_sha256"] == digest
    assert evidence["worker_wheels"] == {
        worker["worker_id"]: digest for worker in evidence["workers"]
    }
    failure = evidence["missing_feature"]
    assert failure["submission_id"]
    assert failure["status"] == "failed"
    assert failure["missing"] == FEATURE_NAMES[0]
    assert set(evidence["predictions"]) == {"inference", "native"}
    assert evidence["data"]["training_input_blocks"] == {"train": 4, "validation": 4}
    assert_quality(evidence["reference_metrics"])
    expected_rows = evidence["data"]["split_rows"]["test"]
    for prediction in evidence["predictions"].values():
        assert set(prediction["worker_wheels"].values()) == {digest}
        assert prediction["sample_count"] == prediction["unique_ids"] == expected_rows
        assert_quality(prediction["metrics"])
    print("XGBOOST_QUALITY_RESULT: " + json.dumps(evidence), flush=True)
