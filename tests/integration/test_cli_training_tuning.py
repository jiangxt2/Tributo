"""Verify independent Tune to formal training with real Ray and XGBoost."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import ray
from click.testing import CliRunner

from tributo.algorithms import build_algorithm_dispatcher
from tributo.cli import _wait_for_job, main
from tributo.exceptions import JobExecutionError
from tributo.exporting.runtime import BundleModelLoader
from tributo.job import TributoClient

pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings(
        "default:unclosed file:ResourceWarning:ray._private.node"
    ),
]


@pytest.fixture
def attached_ray() -> Iterator[None]:
    ray.init(address="local", num_cpus=4, include_dashboard=False)
    try:
        yield
    finally:
        ray.shutdown()


def _write_training_config(tmp_path: Path, profile: str) -> Path:
    roles = {}
    for role, seed in (("train", 7), ("validation", 17)):
        rng = np.random.default_rng(seed)
        values = rng.normal(size=1024).astype(np.float32)
        data = tmp_path / f"{role}.parquet"
        pq.write_table(
            pa.table({"x": values, "y": (values > 0).astype(np.int32)}), data
        )
        roles[role] = {
            "ingestion": {
                "source": {"type": "parquet", "path": str(data)},
                "engine": "ray",
            },
            "features": ["x"],
            "label": "y",
        }
    repository = tmp_path / "bundles"
    config = tmp_path / "execution.json"
    config.write_text(
        json.dumps(
            {
                "algorithm": "xgboost",
                "profile": profile,
                "worker_count": 1,
                "inputs": roles,
                "algorithm_config": {
                    "data": {"label_col": "y"},
                    "model": {
                        "objective": "binary:logistic",
                        "eval_metric": ["logloss"],
                        "max_depth": 6,
                        "nthread": 1,
                    },
                    "training": {"num_rounds": 3},
                    "ray": {"storage_path": str(tmp_path / "train-storage")},
                    "output": {"bundle_uri": str(repository)},
                },
            }
        )
    )
    return config


@pytest.mark.parametrize("profile", ["local", "cluster"])
def test_cli_tune_result_trains_a_loadable_bundle(
    profile: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    if profile == "cluster":
        request.getfixturevalue("attached_ray")
    config = _write_training_config(tmp_path, profile)
    repository = tmp_path / "bundles"
    space = tmp_path / "search.json"
    space.write_text(
        json.dumps(
            {
                "search_space": {
                    "model.max_depth": {"type": "grid_search", "values": [2, 3]}
                }
            }
        )
    )
    selected = tmp_path / "selected.json"
    runner = CliRunner()
    outcome = runner.invoke(
        main,
        [
            "tune",
            "run",
            "--config",
            str(config),
            "--space",
            str(space),
            "--output",
            str(tmp_path / "experiment"),
            "--metric",
            "validation-logloss",
            "--max-concurrent",
            "1",
            "--best-params-out",
            str(selected),
            "--json",
        ],
    )
    assert outcome.exit_code == 0, outcome.output
    assert ray.is_initialized() is (profile == "cluster")
    assert not repository.exists()
    summary = json.loads(outcome.stdout)
    reports = [
        json.loads(path.read_text().splitlines()[-1])
        for path in (tmp_path / "experiment").glob("trials/*/*/result.json")
    ]
    assert {report["config"]["model.max_depth"] for report in reports} == {2, 3}
    winner = next(
        report for report in reports if report["trial_id"] == summary["trial_id"]
    )
    assert summary["objective_value"] == winner["validation-logloss"]
    assert summary["objective_value"] == min(
        report["validation-logloss"] for report in reports
    )
    params = json.loads(selected.read_text())
    assert params == winner["config"] == summary["parameters"]

    dispatcher = build_algorithm_dispatcher()
    with (
        patch(
            "tributo.algorithms.composition.build_algorithm_dispatcher",
            return_value=dispatcher,
        ),
        patch.object(
            dispatcher, "execute_plan", wraps=dispatcher.execute_plan
        ) as execute,
    ):
        trained = runner.invoke(
            main,
            ["algo", "run", "--config", str(config), "--best-params", str(selected)],
        )
    assert trained.exit_code == 0, trained.output
    assert ray.is_initialized() is (profile == "cluster")
    execute.assert_called_once()
    plan = execute.call_args.args[0]
    assert plan.algorithm_config["model"]["max_depth"] == params["model.max_depth"]
    outputs = json.loads(trained.stdout)["outputs"]
    with BundleModelLoader().open(
        outputs["bundle_uri"], expected_manifest_sha256=outputs["manifest_sha256"]
    ) as model:
        assert model.bundle_id == outputs["bundle_id"]
        (name,) = model.model.input_names
        assert all(
            len(values) == 2
            for values in model.predict(
                {name: np.array([[-1], [1]], dtype=np.float32)}
            ).values()
        )


def test_cli_asha_search_stops_a_trial_before_final_report(tmp_path: Path) -> None:
    config = _write_training_config(tmp_path, "local")
    raw = json.loads(config.read_text())
    raw["algorithm_config"]["training"] = {
        "num_rounds": 4,
        "checkpoint_interval_rounds": 1,
    }
    config.write_text(json.dumps(raw))
    space = tmp_path / "search.json"
    space.write_text(
        json.dumps(
            {
                "search_space": {
                    "model.eta": {"type": "grid_search", "values": [1.0, 0.0]}
                }
            }
        )
    )
    outcome = CliRunner().invoke(
        main,
        [
            "tune",
            "run",
            "--config",
            str(config),
            "--space",
            str(space),
            "--output",
            str(tmp_path / "experiment"),
            "--metric",
            "validation-logloss",
            "--max-concurrent",
            "1",
            "--scheduler",
            "asha",
            "--progress-attr",
            "training_rounds",
            "--scheduler-max-t",
            "4",
            "--json",
        ],
    )
    assert outcome.exit_code == 0, outcome.output
    assert not ray.is_initialized()
    summary = json.loads(outcome.stdout)
    reports = [
        json.loads(path.read_text().splitlines()[-1])
        for path in (tmp_path / "experiment").glob("trials/*/*/result.json")
    ]
    reports_by_eta = {report["config"]["model.eta"]: report for report in reports}
    assert summary["parameters"] == {"model.eta": 1.0}
    assert reports_by_eta[1.0]["training_rounds"] == 4
    assert reports_by_eta[0.0]["training_rounds"] < 4
    assert "_tributo_training_completed" not in reports_by_eta[0.0]


def test_cli_jobs_runs_with_selected_params_and_separates_timeout_from_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_training_config(tmp_path, "cluster")
    raw = json.loads(config.read_text())
    raw["algorithm_config"]["model"]["max_depth"] = -1
    raw["ray_options"] = {"jobs": {"submit_job": {"entrypoint_num_cpus": 0.5}}}
    config.write_text(json.dumps(raw))
    selected = tmp_path / "selected.json"
    selected.write_text('{"model.max_depth": 2}')
    monkeypatch.setenv("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
    monkeypatch.setenv(
        "PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    )
    context = ray.init(
        address="local",
        num_cpus=4,
        include_dashboard=True,
        dashboard_host="127.0.0.1",
        dashboard_port=0,
    )
    try:
        address = f"http://{context.dashboard_url}"
        client = TributoClient(address)
        runner = CliRunner()
        submitted = runner.invoke(
            main,
            [
                "algo",
                "run",
                "--config",
                str(config),
                "--master",
                address,
                "--best-params",
                str(selected),
                "--no-wait",
            ],
        )
        assert submitted.exit_code == 0, submitted.output
        job = submitted.stdout.strip().removeprefix("Algorithm Job submitted: ")
        with pytest.raises(JobExecutionError, match="did not reach a terminal state"):
            _wait_for_job(client, job, timeout=0)
        _wait_for_job(client, job, timeout=90)
        (manifest,) = (tmp_path / "bundles").glob("*/manifest.json")
        with BundleModelLoader().open(str(manifest.parent)) as bundle:
            assert bundle.bundle_id == manifest.parent.name

        cancellable = client.submit(
            entrypoint="python -c 'import time; time.sleep(60)'"
        )
        stopped = runner.invoke(main, ["stop", "--address", address, cancellable])
        assert stopped.exit_code == 0, stopped.output
        with pytest.raises(JobExecutionError, match="ended with status STOPPED"):
            _wait_for_job(client, cancellable, timeout=30)
    finally:
        ray.shutdown()
