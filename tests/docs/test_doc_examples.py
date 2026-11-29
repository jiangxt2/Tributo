"""Execution tests for repository-backed documentation examples."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pyarrow.dataset as ds
import pyarrow.parquet as pq

from tributo.config import AlgorithmExecutionConfig

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_quickstart_examples_execute(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    runpy.run_path(
        str(
            REPOSITORY_ROOT
            / "docs"
            / "examples"
            / "doc_code"
            / "create_quickstart_data.py"
        ),
        run_name="__main__",
    )

    workspace = tmp_path / "tributo-quickstart"
    table = pq.read_table(workspace / "input.parquet")

    assert table.num_rows == 8
    assert table.column_names == ["message_count", "call_duration", "label"]
    assert table.column("label").to_pylist() == [0, 0, 0, 1, 1, 1, 0, 1]

    target = workspace / "output"
    script = REPOSITORY_ROOT / "docs" / "examples" / "doc_code" / "local_data.py"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPOSITORY_ROOT / "src")
    environment["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] = "0"
    environment["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
    completed = subprocess.run(
        [sys.executable, str(script), str(workspace / "input.parquet"), str(target)],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
        timeout=90,
    )

    assert "committed=True" in completed.stdout
    assert ds.dataset(target, format="parquet").to_table().equals(table)


def test_pu_execution_request_is_valid() -> None:
    request = AlgorithmExecutionConfig.model_validate_json(
        (
            REPOSITORY_ROOT / "docs" / "examples" / "doc_code" / "pu_execution.json"
        ).read_text(encoding="utf-8")
    )
    training = request.algorithm_config

    assert request.algorithm == "pu"
    assert request.worker_count == 2
    assert training["loss"]["class_prior"] == 0.3
    assert training["output"]["bundle_uri"] == "/shared/models/pu-fraud"
