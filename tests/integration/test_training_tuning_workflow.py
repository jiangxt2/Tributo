"""Exercise the SDK and CLI training workflow with Ray and a real Bundle."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import ray
from click.testing import CliRunner

from tributo.algorithms import build_algorithm_dispatcher
from tributo.algorithms.api import ResolvedAlgorithmPlan
from tributo.cli import _algorithm_execution_inputs, main
from tributo.config import AlgorithmExecutionConfig
from tributo.exporting.runtime import BundleModelLoader

pytestmark = [
    pytest.mark.integration,
    # Ray 2.59's macOS reaper can emit this warning even after shutdown succeeds.
    pytest.mark.filterwarnings(
        "default:unclosed file:ResourceWarning:ray._private.node"
    ),
]


def _execution_config(
    root: Path, profile: str, *, worker_count: int = 1
) -> dict[str, Any]:
    inputs = {}
    for role, seed in (("train", 9), ("validation", 17)):
        rng = np.random.default_rng(seed)
        rows = 2048 if worker_count == 1 else 640_000
        x, y = rng.normal(size=(2, rows)).astype(np.float32)
        table = pa.table({"x": x, "y": y, "label": (x + y > 0).astype(np.int64)})
        if worker_count == 1:
            path = root / f"{role}.parquet"
            pq.write_table(table, path)
        else:
            path = root / role
            path.mkdir()
            for index, block in enumerate(table.to_batches(max_chunksize=rows // 4)):
                pq.write_table(
                    pa.Table.from_batches([block]), path / f"part-{index}.parquet"
                )
        inputs[role] = {
            "ingestion": {
                "engine": "ray",
                "source": {"type": "parquet", "path": str(path)},
            },
            "features": ["x", "y"],
            "label": "label",
        }
    return {
        "algorithm": "xgboost",
        "profile": profile,
        "worker_count": worker_count,
        "inputs": inputs,
        "algorithm_config": {
            "data": {"label_col": "label"},
            "model": {
                "objective": "binary:logistic",
                "max_depth": 6,
                "eval_metric": ["logloss"],
                "nthread": 1,
                "seed": 7,
            },
            "training": {
                "num_rounds": 3,
                "early_stopping_rounds": 2,
                "selection_metric": "logloss",
                "maximize": False,
            },
            "ray": {"storage_path": str(root / "checkpoints")},
            "output": {"bundle_uri": str(root / "bundles")},
        },
        "tuning": {
            "enabled": True,
            "search_space": {
                "model.max_depth": {"type": "grid_search", "values": [2, 3]}
            },
            "metric": "validation-logloss",
            "mode": "min",
            "max_concurrent_trials": 1,
        },
    }


@pytest.fixture(scope="module")
def attached_ray():
    """Keep an externally owned runtime alive across the attached cases."""
    ray.init(address="local", num_cpus=6, include_dashboard=False)
    try:
        yield
    finally:
        ray.shutdown()


@pytest.mark.parametrize("interface", ["sdk", "cli"])
@pytest.mark.parametrize("profile", ["local", "cluster"])
def test_tuned_training_loads_final_bundle(
    tmp_path: Path, interface: str, profile: str, request: pytest.FixtureRequest
) -> None:
    if profile == "cluster":
        request.getfixturevalue("attached_ray")
    raw = _execution_config(tmp_path, profile)
    if interface == "cli" and profile == "local":
        # Exercise native options through JSON, both trials and the formal trainer.
        raw["ray_options"] = {
            "train": {
                "scaling_config": {"placement_strategy": "PACK"},
                "iter_batches": {"prefetch_batches": 2},
            },
            "tune": {"tune_config": {"reuse_actors": False}},
        }
    config = AlgorithmExecutionConfig.model_validate(raw)
    execution, inputs, resolution = _algorithm_execution_inputs(config)
    dispatcher = build_algorithm_dispatcher()
    formal_plans: list[ResolvedAlgorithmPlan] = []
    execute_plan = dispatcher.execute_plan

    def capture(plan: ResolvedAlgorithmPlan, *args: Any, **kwargs: Any):
        formal_plans.append(plan)
        return execute_plan(plan, *args, **kwargs)

    dispatcher_patch = (
        patch(
            "tributo.algorithms.composition.build_algorithm_dispatcher",
            return_value=dispatcher,
        )
        if interface == "cli"
        else nullcontext()
    )
    with (
        dispatcher_patch,
        patch.object(dispatcher, "execute_plan", side_effect=capture),
    ):
        if interface == "sdk":
            result = dispatcher.execute(
                execution, inputs, resolution_context=resolution
            )
            assert result.execution.status == "succeeded"
            outputs, summary = result.execution.outputs, result.tuning
        else:
            path = tmp_path / "execution.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            result = CliRunner().invoke(main, ["algo", "run", "--config", str(path)])
            assert result.exit_code == 0, result.output
            payload = json.loads(result.stdout)
            outputs, summary = payload["outputs"], payload["tuning"]
    assert ray.is_initialized() is (profile == "cluster")
    assert summary is not None
    depth = summary["parameters"]["model.max_depth"]
    assert depth in {2, 3}
    terminal_reports = [
        json.loads(path.read_text().splitlines()[-1])
        for path in (tmp_path / "checkpoints" / "tuning").glob("*/*/result.json")
    ]
    assert {report["config"]["model.max_depth"] for report in terminal_reports} == {
        2,
        3,
    }
    winner = min(terminal_reports, key=lambda report: report["validation-logloss"])
    assert depth == winner["config"]["model.max_depth"]
    assert summary["objective_value"] == winner["validation-logloss"]
    assert len(formal_plans) == 1
    if "ray_options" in raw:
        assert formal_plans[0].ray_options == {"train": raw["ray_options"]["train"]}
    assert formal_plans[0].algorithm_config["model"]["max_depth"] == depth
    with BundleModelLoader().open(
        outputs["bundle_uri"], expected_manifest_sha256=outputs["manifest_sha256"]
    ) as bundle:
        assert bundle.bundle_id == outputs["bundle_id"]
        (name,) = bundle.model.input_names
        predictions = bundle.predict({name: np.ones((2, 2), dtype=np.float32)})
        assert predictions and all(len(value) == 2 for value in predictions.values())
