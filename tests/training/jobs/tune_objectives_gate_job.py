"""Verify final objectives and best-trial selection for all built-in implementations."""

from __future__ import annotations

import argparse
import ast
import json
import math
import traceback
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import ray
from click.testing import CliRunner
from ray import tune

from tributo.algorithms.api import AlgorithmOperation
from tributo.cli import _algorithm_execution_inputs
from tributo.cli import main as tune_cli
from tributo.config import AlgorithmExecutionConfig
from tributo.training.portable_tune import PortableTuneRunner, resolve_tune_objective
from tributo.training.registry import _registry


@dataclass(frozen=True)
class Case:
    algorithm: str
    path: str
    candidates: tuple[int | float, int | float]
    implementation: str | None = None
    binary_objective: bool = False

    @property
    def name(self) -> str:
        return (
            "xgboost-binary"
            if self.binary_objective
            else self.implementation or self.algorithm
        )


CASES = (
    Case("xgboost", "model.max_depth", (1, 3)),
    Case("xgboost", "training.num_rounds", (1, 3), binary_objective=True),
    Case("lightgbm", "training.num_rounds", (1, 3)),
    Case("dnn", "optimizer.learning_rate", (0.01, 0.1)),
    Case("pu", "optimizer.learning_rate", (0.01, 0.1)),
    Case("linear_regression", "learning_rate", (0.02, 0.2)),
    Case("logistic_regression", "learning_rate", (0.02, 0.2)),
    Case("kmeans", "max_iter", (1, 4)),
    Case("random_forest", "max_depth", (1, 4), "tributo.official.random_forest.joblib"),
    Case(
        "random_forest",
        "max_depth",
        (1, 4),
        "tributo.official.random_forest.native_ensemble",
    ),
    Case("x_learner", "model.outcome.max_depth", (2, 4)),
)


def write_input(root: Path) -> Path:
    rng = np.random.default_rng(7)
    size = 128
    x = rng.uniform(-1, 1, size=size)
    z = rng.uniform(-1, 1, size=size)
    treatment = (np.arange(size) % 2).astype(np.int32)
    table = pa.table(
        {
            "x": x,
            "z": z,
            "label": (x + z > 0).astype(np.int32),
            "target": 2 * x + 0.5 * z,
            "outcome": 0.25 * x + treatment * (1 + 0.5 * z),
            "treatment": treatment,
            "row_id": [f"row-{i}" for i in range(size)],
        }
    )
    dataset = root / "input"
    dataset.mkdir(exist_ok=True)
    for i in range(4):
        pq.write_table(table.slice(i * 32, 32), dataset / f"part-{i}.parquet")
    return dataset


def configuration(case: Case, root: Path, dataset: Path) -> AlgorithmExecutionConfig:
    algorithm = case.algorithm
    label = "label"
    features = ["x", "z"]
    config: dict[str, Any] = {"output": {"bundle_uri": str(root / "bundle")}}
    if algorithm == "xgboost":
        objective = "binary:logistic" if case.binary_objective else "reg:squarederror"
        label = "label" if case.binary_objective else "target"
        config.update(
            data={"label_col": label},
            model={"objective": objective, "nthread": 1},
            training={"num_rounds": 3},
        )
    elif algorithm == "lightgbm":
        label = "target"
        config.update(
            data={"label_col": label},
            model={"min_data_in_leaf": 2, "verbosity": -1},
            training={"num_rounds": 1},
        )
    elif algorithm in {"dnn", "pu"}:
        config.update(
            model={"input_features": 2, "hidden_units": [8, 4]},
            loss={"type": "nnpu", "class_prior": 0.5} if algorithm == "pu" else {},
            optimizer={"learning_rate": 0.01},
            training={"epochs": 1, "batch_size": 32, "seed": 7},
        )
    elif algorithm == "linear_regression":
        label = "target"
    elif algorithm == "kmeans":
        label = None
        config.update(n_clusters=3)
    elif algorithm == "random_forest":
        config.update(n_estimators=6)
    elif algorithm == "x_learner":
        label = "outcome"
        config.update(
            data={
                "feature_columns": features,
                "identity_col": "row_id",
                "outcome_col": label,
                "treatment_col": "treatment",
            },
            model={
                name: {"max_depth": 2, "eta": 0.25, "nthread": 1}
                for name in ("outcome", "effect", "propensity")
            },
            training={"num_rounds": 1, "cross_fit_folds": 2, "seed": 7},
        )
        features = [*features, "treatment", "row_id"]
    if algorithm in {"xgboost", "lightgbm", "dnn", "pu", "x_learner"}:
        config["ray"] = {"storage_path": str(root / "checkpoints")}
    return AlgorithmExecutionConfig.model_validate(
        {
            "algorithm": algorithm,
            "implementation_id": case.implementation,
            "profile": "cluster",
            "worker_count": 2 if algorithm == "lightgbm" else 1,
            "input": {
                "ingestion": {
                    "source": {"type": "parquet", "path": str(dataset)},
                    "engine": "ray",
                },
                "features": features,
                "label": label,
            },
            "algorithm_config": config,
        }
    )


def _verify_binary_cli(
    case: Case, config: AlgorithmExecutionConfig, case_root: Path
) -> list[float]:
    config_path = case_root / "execution.json"
    config_path.write_text(config.model_dump_json(exclude_none=True), encoding="utf-8")
    space_path = case_root / "search.json"
    space_path.write_text(
        json.dumps(
            {
                "search_space": {
                    case.path: {"type": "grid_search", "values": list(case.candidates)}
                },
            }
        ),
        encoding="utf-8",
    )
    output = case_root / "cli"
    result = CliRunner().invoke(
        tune_cli,
        [
            "tune",
            "run",
            "--config",
            str(config_path),
            "--space",
            str(space_path),
            "--output",
            str(output),
            "--max-concurrent",
            "1",
            "--fail-fast",
        ],
    )
    assert result.exit_code == 0, result.output
    best = ast.literal_eval(
        next(
            line.removeprefix("Best parameters: ")
            for line in result.output.splitlines()
            if line.startswith("Best parameters: ")
        )
    )
    trials = [
        json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
        for path in (output / "trials").glob("*/*/result.json")
    ]
    assert len(trials) == 2
    assert sorted(trial["config"][case.path] for trial in trials) == sorted(
        case.candidates
    )
    scores = [float(trial["train-logloss"]) for trial in trials]
    assert all(math.isfinite(score) for score in scores)
    assert (
        best[case.path]
        == min(trials, key=lambda row: row["train-logloss"])["config"][case.path]
    )
    return scores


def verify(case: Case, root: Path, dataset: Path) -> dict[str, object]:
    case_root = root / case.name
    config = configuration(case, case_root, dataset)
    request, inputs, resolution = _algorithm_execution_inputs(config)
    descriptor = _registry.distributed_descriptor(
        case.algorithm, AlgorithmOperation.FIT, case.implementation
    )
    metric, mode = resolve_tune_objective(descriptor, request, None, None)
    runner = PortableTuneRunner(
        descriptor,
        request,
        tune.TuneConfig(max_concurrent_trials=1),
        {case.path: tune.grid_search(list(case.candidates))},
        inputs,
        resolution,
    )
    grid = runner.run(
        run_config=tune.RunConfig(
            name="trials",
            storage_path=str(case_root),
            failure_config=tune.FailureConfig(fail_fast=True),
            verbose=0,
        )
    )
    records = list(grid)
    assert len(records) == 2
    assert all(record.error is None for record in records), grid.errors
    assert sorted(record.config[case.path] for record in records) == sorted(
        case.candidates
    )
    values = [float(record.metrics[metric]) for record in records]
    assert all(math.isfinite(value) for value in values)
    best = grid.get_best_result(metric=metric, mode=mode)
    assert float(best.metrics[metric]) == (
        min(values) if mode == "min" else max(values)
    )
    assert not (case_root / "bundle").exists()
    cli_evidence = {}
    if case.binary_objective:
        assert (metric, mode) == ("train-logloss", "min")
        cli_evidence["cli_scores"] = _verify_binary_cli(case, config, case_root)
    return {
        **cli_evidence,
        "implementation": case.name,
        "metric": metric,
        "mode": mode,
        "scores": values,
        "best": best.config[case.path],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--only", nargs="+", choices=[case.name for case in CASES])
    args = parser.parse_args()
    builtins = {
        entry.load().registration.implementation.implementation_id
        for entry in entry_points(group="tributo.algorithms")
        if entry.value.startswith("tributo.algorithms.builtin.")
    }
    covered = {
        _registry.distributed_descriptor(
            case.algorithm, AlgorithmOperation.FIT, case.implementation
        ).registration.implementation.implementation_id
        for case in CASES
    }
    assert covered == builtins, (builtins, covered)
    assert len({case.name for case in CASES}) == len(CASES)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    dataset = write_input(root)
    if args.local:
        ray.init(
            address="local",
            num_cpus=8,
            include_dashboard=False,
            _temp_dir=str(root / "ray"),
            _node_ip_address="127.0.0.1",
        )
    else:
        ray.init(address="auto")
    failed = []
    try:
        for case in CASES:
            if args.only and case.name not in args.only:
                continue
            print(f"START {case.name}", flush=True)
            try:
                result = verify(case, root, dataset)
                print("PASS " + json.dumps(result, sort_keys=True), flush=True)
                (root / f"{case.name}.json").write_text(
                    json.dumps(result, indent=2, sort_keys=True) + "\n"
                )
            except Exception:
                failed.append(case.name)
                traceback.print_exc()
                print(f"FAIL {case.name}", flush=True)
    finally:
        ray.shutdown()
    if failed:
        raise SystemExit("Failed Tune objectives: " + ", ".join(failed))


if __name__ == "__main__":
    main()
