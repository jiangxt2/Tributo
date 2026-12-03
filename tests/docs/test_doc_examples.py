"""Execution tests for repository-backed documentation examples."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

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
        [
            sys.executable,
            str(script),
            "tributo-quickstart/input.parquet",
            "tributo-quickstart/output",
        ],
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


@pytest.mark.parametrize(
    "algorithm",
    [
        pytest.param("dnn", id="dnn-two-worker-input"),
        pytest.param("pu", id="pu-positive-and-unlabeled-input"),
        pytest.param("x_learner", id="uplift-treatment-and-outcome-input"),
    ],
)
def test_generated_algorithm_recipe_has_usable_inputs(
    algorithm: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    examples = REPOSITORY_ROOT / "docs" / "examples" / "doc_code"
    monkeypatch.syspath_prepend(str(examples))
    recipe = runpy.run_path(str(examples / "algorithm_examples.py"))
    workspace = tmp_path / algorithm
    recipe["prepare"](workspace, algorithm, recipe["ExecutionProfile"].LOCAL)

    config = AlgorithmExecutionConfig.model_validate_json(
        (workspace / "execution.json").read_text(encoding="utf-8")
    )
    train = pq.read_table(workspace / "train.parquet")
    test = pq.read_table(workspace / "test.parquet")
    projected = [*config.input.features, config.input.label]

    assert config.algorithm == algorithm
    assert config.input.label is not None
    assert config.worker_count == 2
    assert set(projected).issubset(train.column_names)
    assert test.num_rows == 128
    assert len(set(test["row_id"].to_pylist())) == 128
    assert set(train["row_id"].to_pylist()).isdisjoint(test["row_id"].to_pylist())
    if algorithm == "x_learner":
        assert set(train["treatment"].to_pylist()) == {0, 1}
        assert set(train["outcome"].to_pylist()) == {0, 1}
        assert config.algorithm_config["data"]["feature_columns"] == ["usage", "tenure"]
    else:
        parts = sorted((workspace / "train.parquet").glob("part-*.parquet"))
        assert len(parts) == 4
        assert all(part.stat().st_size > 1024 * 1024 for part in parts)
        assert set(train[config.input.label].to_pylist()) == {0, 1}
        if algorithm == "pu":
            observed = train["confirmed_positive"].to_numpy()
            actual = train["label"].to_numpy()
            assert actual[observed == 1].all()
            assert abs(actual[observed == 0].mean() - 0.5) < 0.01
