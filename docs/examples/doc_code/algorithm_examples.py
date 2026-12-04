"""Prepare released DNN, PU, and X-Learner recipes and score their Bundles."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from importlib.metadata import entry_points
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from classification_case import FEATURES, connect, ingestion, write_json
from ray import tune as ray_tune

from tributo.algorithms import (
    AlgorithmRequest,
    ExecutionProfile,
    ExecutionRequest,
    InputBinding,
    build_algorithm_dispatcher,
)
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.config import AlgorithmExecutionConfig
from tributo.inference import (
    BundleModelReference,
    InferenceRequest,
    InputBindingSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    RayExecutionPolicy,
    TensorInputBinding,
    TensorOutputBinding,
    run_inference,
)
from tributo.integrations.algorithm_inputs import (
    INGESTION_RESOLVER_ID,
    IngestionInputInvocation,
)
from tributo.training.portable_tune import PortableTuneRunner, extract_best_params

LEARNING_RATES = (0.005, 0.01)


def write_examples(workspace: Path, uplift: bool) -> None:
    train_rows = 1_024 if uplift else 640_000
    for name, seed, rows in (("train", 31, train_rows), ("test", 41, 128)):
        rng = np.random.default_rng(seed)
        usage, tenure = rng.normal(size=(2, rows)).astype(np.float32)
        signal = usage + 0.6 * tenure
        treatment = rng.integers(0, 2, size=rows)
        response_probability = 1.0 / (
            1.0 + np.exp(-(signal + treatment * (0.4 + 0.6 * usage)))
        )
        labels = signal > 0
        selection = rng.random(rows)
        confirmed_positive = labels & (selection < 0.5)
        if not uplift:
            # Sample positives separately from the unchanged unlabeled
            # population so the PU class prior is 0.5.
            confirmed_positive = selection < 0.25
            reflected = confirmed_positive & ~labels
            usage[reflected] *= -1
            tenure[reflected] *= -1
            signal = usage + 0.6 * tenure
            labels = signal > 0
            response_probability = 1.0 / (
                1.0 + np.exp(-(signal + treatment * (0.4 + 0.6 * usage)))
            )
        table = pa.table(
            {
                "row_id": np.arange(seed * 1_000_000, seed * 1_000_000 + rows),
                "usage": usage,
                "tenure": tenure,
                "label": labels.astype(np.int64),
                "confirmed_positive": confirmed_positive.astype(np.int64),
                "treatment": treatment,
                "outcome": rng.binomial(1, response_probability),
            }
        )
        target = workspace / f"{name}.parquet"
        if name == "train" and not uplift:
            target.mkdir()
            block = rows // 4
            for index in range(4):
                pq.write_table(
                    table.slice(index * block, block), target / f"part-{index}.parquet"
                )
        else:
            pq.write_table(table, target)


def torch_configuration(workspace: Path, algorithm: str) -> dict:
    return {
        "model": {"input_features": 2, "hidden_units": [8, 4]},
        "loss": {"type": "nnpu", "class_prior": 0.5} if algorithm == "pu" else {},
        "optimizer": {"learning_rate": 0.01},
        "training": {"epochs": 2, "batch_size": 8_192, "seed": 7},
        "ray": {"storage_path": str(workspace / "checkpoints")},
        "output": {"bundle_uri": str(workspace / "bundle")},
    }


def uplift_configuration(workspace: Path) -> dict:
    booster = {"eta": 0.2, "max_depth": 2, "nthread": 1, "seed": 7}
    return {
        "data": {
            "feature_columns": list(FEATURES),
            "identity_col": "row_id",
            "outcome_col": "outcome",
            "treatment_col": "treatment",
        },
        "model": {"outcome": booster, "effect": booster, "propensity": booster},
        "training": {"num_rounds": 2, "cross_fit_folds": 2, "seed": 7},
        "ray": {"storage_path": str(workspace / "checkpoints")},
        "output": {"bundle_uri": str(workspace / "bundle")},
    }


def prepare(workspace: Path, algorithm: str, profile: ExecutionProfile) -> None:
    workspace.mkdir(parents=True, exist_ok=False)
    uplift = algorithm == "x_learner"
    write_examples(workspace, uplift)
    label = (
        "outcome" if uplift else "confirmed_positive" if algorithm == "pu" else "label"
    )
    features = (*FEATURES, "treatment", "row_id") if uplift else FEATURES
    execution = AlgorithmExecutionConfig.model_validate(
        {
            "algorithm": algorithm,
            "profile": profile.value,
            "worker_count": 2,
            "input": {
                "ingestion": ingestion(workspace / "train.parquet").model_dump(
                    mode="json"
                ),
                "features": list(features),
                "label": label,
            },
            "algorithm_config": (
                uplift_configuration(workspace)
                if uplift
                else torch_configuration(workspace, algorithm)
            ),
        }
    )
    write_json(
        workspace / "execution.json",
        execution.model_dump(mode="json", exclude_none=True),
    )
    print(f"Prepared {workspace / 'execution.json'}.")


def execution_inputs(
    config: AlgorithmExecutionConfig,
) -> tuple[ExecutionRequest, InputExecutionContext, InputResolutionContext]:
    inputs = {"training": IngestionInputInvocation(request=config.input.ingestion)}
    request = ExecutionRequest(
        profile=config.profile,
        worker_count=config.worker_count,
        algorithm_request=AlgorithmRequest(
            algorithm=config.algorithm,
            operation=config.operation,
            algorithm_config=config.algorithm_config,
            input_binding=InputBinding(
                name="train",
                resolver_id=INGESTION_RESOLVER_ID,
                reference="training",
                feature_names=tuple(config.input.features),
                label_name=config.input.label,
            ),
        ),
    )
    return (
        request,
        InputExecutionContext(inputs),
        InputResolutionContext(values=inputs),
    )


def tune(workspace: Path, profile: ExecutionProfile) -> None:
    config = AlgorithmExecutionConfig.model_validate_json(
        (workspace / "execution.json").read_text(encoding="utf-8")
    )
    if config.algorithm not in {"dnn", "pu"}:
        raise ValueError("This Tune example supports DNN and PU")
    request, inputs, resolution = execution_inputs(config)
    descriptor = entry_points(group="tributo.algorithms", name=config.algorithm)[
        config.algorithm
    ].load()
    runner = PortableTuneRunner(
        descriptor,
        replace(request, profile=ExecutionProfile.CLUSTER),
        ray_tune.TuneConfig(metric="train_loss", mode="min", max_concurrent_trials=1),
        {"optimizer.learning_rate": ray_tune.grid_search(list(LEARNING_RATES))},
        inputs,
        resolution,
    )
    with connect(profile):
        results = runner.run(
            run_config=ray_tune.RunConfig(
                name=f"{config.algorithm}-learning-rate",
                storage_path=str(workspace / "tune"),
            )
        )
        rates = sorted(trial.config["optimizer.learning_rate"] for trial in results)
        if results.num_errors or rates != list(LEARNING_RATES):
            raise RuntimeError("Both learning-rate trials must complete")
        if any(not np.isfinite(trial.metrics["train_loss"]) for trial in results):
            raise RuntimeError("Each trial must report finite training loss")
        best = extract_best_params(results, metric="train_loss", mode="min")
    write_json(workspace / "best-parameters.json", best)
    print(f"Selected learning rate {best['optimizer.learning_rate']}.")


def train(workspace: Path, profile: ExecutionProfile) -> None:
    raw = json.loads((workspace / "execution.json").read_text(encoding="utf-8"))
    raw["profile"] = profile.value
    best_parameters = workspace / "best-parameters.json"
    if best_parameters.is_file():
        selected = json.loads(best_parameters.read_text(encoding="utf-8"))
        raw["algorithm_config"]["optimizer"]["learning_rate"] = selected[
            "optimizer.learning_rate"
        ]
    config = AlgorithmExecutionConfig.model_validate(raw)
    request, inputs, resolution = execution_inputs(config)
    result = build_algorithm_dispatcher().execute(
        request, inputs, resolution_context=resolution
    )
    receipt = result.execution_receipt
    if result.execution.status != "succeeded" or receipt is None:
        raise RuntimeError("Training failed to publish a Bundle")
    write_json(
        workspace / "training-result.json",
        {
            "algorithm": config.algorithm,
            "bundle_uri": result.execution.outputs["bundle_uri"],
            "manifest_sha256": result.execution.outputs["manifest_sha256"],
            "algorithm_config": config.algorithm_config,
            "metrics": dict(result.execution.metrics),
            "receipt": receipt.to_dict(),
        },
    )
    print(f"Published {result.execution.outputs['bundle_uri']}.")
    print(
        "Training metrics " + json.dumps(dict(result.execution.metrics), sort_keys=True)
    )


def predict(workspace: Path, profile: ExecutionProfile) -> None:
    summary = json.loads(
        (workspace / "training-result.json").read_text(encoding="utf-8")
    )
    uplift = summary["algorithm"] == "x_learner"
    output = "cate" if uplift else "score"
    if uplift:
        tensors = (
            TensorOutputBinding(tensor_name="cate", column="cate", semantic="score"),
            TensorOutputBinding(
                tensor_name="quadrant", column="quadrant", semantic="label"
            ),
            *(
                TensorOutputBinding(tensor_name=name, column=name, semantic="score")
                for name in ("mu0", "mu1", "tau0", "tau1", "propensity")
            ),
        )
    else:
        tensors = (
            TensorOutputBinding(
                tensor_name="output",
                column="score",
                semantic="score",
                squeeze_singleton=True,
            ),
        )
    request = InferenceRequest(
        model=BundleModelReference(
            uri=summary["bundle_uri"],
            expected_manifest_sha256=summary["manifest_sha256"],
        ),
        input=ingestion(workspace / "test.parquet"),
        input_binding=InputBindingSpec(
            tensors=(
                TensorInputBinding(
                    tensor_name="float_input" if uplift else "features",
                    columns=FEATURES,
                    dtype="float32",
                ),
            ),
            passthrough_columns=("row_id",),
        ),
        output_binding=OutputBindingSpec(tensors=tensors),
        execution=RayExecutionPolicy(batch_size=32, concurrency=1),
        result_sink=ParquetResultSinkRequest(uri=str(workspace / "predictions")),
    )
    with connect(profile):
        result = run_inference(request)
    if result.status != "succeeded":
        raise RuntimeError(f"Batch inference failed: {result.failure}")
    table = pq.read_table(workspace / "predictions").sort_by("row_id")
    source = pq.read_table(workspace / "test.parquet", columns=["row_id"])
    if not table["row_id"].equals(source["row_id"]) or not np.all(
        np.isfinite(np.asarray(table[output].to_pylist(), dtype=np.float64))
    ):
        raise RuntimeError("Expected one finite prediction per held-out row")
    print(f"Read back {table.num_rows} {output} values for {summary['algorithm']}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "tune", "train", "predict"))
    parser.add_argument("algorithm", choices=("dnn", "pu", "x_learner"))
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--profile", choices=("local", "cluster"), default="local")
    args = parser.parse_args()
    profile = ExecutionProfile(args.profile)
    if args.action == "prepare":
        prepare(args.workspace.resolve(), args.algorithm, profile)
    elif args.action == "tune":
        tune(args.workspace.resolve(), profile)
    elif args.action == "train":
        train(args.workspace.resolve(), profile)
    else:
        predict(args.workspace.resolve(), profile)


if __name__ == "__main__":
    main()
