"""Tune, train, and use an XGBoost classifier on Tributo's Ray runtime."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from importlib.metadata import entry_points, version
from pathlib import Path
from typing import Iterator
from urllib.request import Request, urlopen

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray import tune

from tributo.algorithms import (
    AlgorithmOperation,
    AlgorithmRequest,
    ExecutionProfile,
    ExecutionRequest,
    InputBinding,
    InputBindingSet,
    build_algorithm_dispatcher,
)
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.data import IngestionRequest, ParquetSourceConfig, ReadOptions
from tributo.exporting.bundle_reader import BundleReader
from tributo.exporting.models import BundleRef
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
from tributo.serving import start_serving, stop_serving
from tributo.training.portable_tune import PortableTuneRunner, extract_best_params

FEATURES = ("usage", "tenure")
METRIC = "validation-logloss"
MAX_DEPTHS = (2, 3)


def prepare(workspace: Path) -> None:
    """Create independent, reproducible train, validation, and test data."""
    workspace.mkdir(parents=True, exist_ok=False)
    # Keep training files large enough for Ray's Parquet reader to retain
    # more than one physical block for the two training workers.
    for name, seed, rows in (
        ("train", 7, 640_000),
        ("validation", 17, 640_000),
        ("test", 29, 128),
    ):
        generator = np.random.default_rng(seed)
        usage, tenure = generator.normal(size=(2, rows)).astype(np.float32)
        table = pa.table(
            {
                "row_id": np.arange(seed * 1_000_000, seed * 1_000_000 + rows),
                "usage": usage,
                "tenure": tenure,
                "label": (usage + 0.6 * tenure > 0).astype(np.int64),
            }
        )
        target = workspace / name
        target.mkdir()
        block_rows = rows // 4
        for index in range(4):
            pq.write_table(
                table.slice(index * block_rows, block_rows),
                target / f"part-{index}.parquet",
            )


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def ingestion(path: Path) -> IngestionRequest:
    return IngestionRequest(
        engine="ray",
        source=ParquetSourceConfig(path=str(path)),
        read_options=ReadOptions(target_parallelism=4),
    )


def training_request(workspace: Path, profile: ExecutionProfile, max_depth: int):
    inputs = {
        name: IngestionInputInvocation(request=ingestion(workspace / name))
        for name in ("train", "validation")
    }
    request = ExecutionRequest(
        profile=profile,
        worker_count=2,
        algorithm_request=AlgorithmRequest(
            algorithm="xgboost",
            operation=AlgorithmOperation.FIT,
            input_binding=InputBindingSet(
                bindings=tuple(
                    InputBinding(
                        name=name,
                        resolver_id=INGESTION_RESOLVER_ID,
                        reference=name,
                        feature_names=FEATURES,
                        label_name="label",
                    )
                    for name in inputs
                )
            ),
            algorithm_config={
                "data": {"label_col": "label"},
                "model": {
                    "objective": "binary:logistic",
                    "tree_method": "hist",
                    "max_depth": max_depth,
                    "learning_rate": 0.2,
                    "eval_metric": ["logloss", "auc"],
                    "seed": 7,
                    "nthread": 1,
                },
                "training": {
                    "num_rounds": 8,
                    "early_stopping_rounds": 3,
                    "selection_metric": "logloss",
                    "maximize": False,
                },
                "ray": {"storage_path": str(workspace / "checkpoints")},
                "output": {"bundle_uri": str(workspace / "bundle")},
            },
        ),
    )
    return request, InputExecutionContext(inputs), InputResolutionContext(values=inputs)


@contextmanager
def connect(profile: ExecutionProfile) -> Iterator[None]:
    address = "local" if profile is ExecutionProfile.LOCAL else "auto"
    ray.init(address=address)
    try:
        yield
    finally:
        ray.shutdown()


def tune_model(workspace: Path, profile: ExecutionProfile) -> None:
    descriptor = entry_points(
        group="tributo.algorithms", name="xgboost.framework_native"
    )["xgboost.framework_native"].load()
    request, inputs, resolution = training_request(
        workspace, ExecutionProfile.CLUSTER, max_depth=MAX_DEPTHS[0]
    )
    runner = PortableTuneRunner(
        descriptor,
        request,
        tune.TuneConfig(metric=METRIC, mode="min", max_concurrent_trials=1),
        {"model.max_depth": tune.grid_search(list(MAX_DEPTHS))},
        inputs,
        resolution,
    )
    with connect(profile):
        results = runner.run(
            run_config=tune.RunConfig(
                name="xgboost-depth", storage_path=str(workspace / "tune")
            )
        )
        depths = sorted(trial.config["model.max_depth"] for trial in results)
        if results.num_errors or depths != list(MAX_DEPTHS):
            raise RuntimeError("Both configured Tune trials must complete")
        if any(not np.isfinite(trial.metrics[METRIC]) for trial in results):
            raise RuntimeError("Tune must report finite validation logloss")
        selected = extract_best_params(results, metric=METRIC, mode="min")
    write_json(workspace / "best-parameters.json", selected)
    print(f"Tuned max_depth {depths}. Selected {selected['model.max_depth']}.")


def train_model(workspace: Path, profile: ExecutionProfile) -> None:
    params = json.loads(
        (workspace / "best-parameters.json").read_text(encoding="utf-8")
    )
    request, inputs, resolution = training_request(
        workspace, profile, params["model.max_depth"]
    )
    result = build_algorithm_dispatcher().execute(
        request, inputs, resolution_context=resolution
    )
    receipt = result.execution_receipt
    if result.execution.status != "succeeded" or receipt is None:
        raise RuntimeError("Training did not produce a successful execution receipt")
    outputs = result.execution.outputs
    bundle = BundleRef(
        canonical_uri=outputs["bundle_uri"],
        bundle_id=outputs["bundle_id"],
        manifest_sha256=outputs["manifest_sha256"],
    )
    manifest = BundleReader().read_manifest(bundle)
    if len(receipt.workers) != 2 or "inference" not in manifest.roles:
        raise RuntimeError(
            "Training must use two workers and publish the inference role"
        )
    write_json(
        workspace / "training-result.json",
        {
            "tributo": version("tributo"),
            "ray": ray.__version__,
            "bundle_uri": bundle.canonical_uri,
            "bundle_id": bundle.bundle_id,
            "manifest_sha256": bundle.manifest_sha256,
            "roles": sorted(manifest.roles),
            "validation_logloss": result.execution.metrics[METRIC],
            "execution_receipt": receipt.to_dict(),
        },
    )
    print(
        f"Published {bundle.bundle_id} with roles {', '.join(sorted(manifest.roles))}."
    )


def training_result(workspace: Path) -> dict:
    return json.loads((workspace / "training-result.json").read_text(encoding="utf-8"))


def predict(workspace: Path, profile: ExecutionProfile) -> None:
    bundle = training_result(workspace)
    request = InferenceRequest(
        model=BundleModelReference(
            uri=bundle["bundle_uri"],
            expected_manifest_sha256=bundle["manifest_sha256"],
            role="inference",
        ),
        input=ingestion(workspace / "test"),
        input_binding=InputBindingSpec(
            tensors=(
                TensorInputBinding(
                    tensor_name="float_input", columns=FEATURES, dtype="float32"
                ),
            ),
            passthrough_columns=("row_id",),
        ),
        output_binding=OutputBindingSpec(
            tensors=(
                TensorOutputBinding(
                    tensor_name="label", column="prediction", semantic="label"
                ),
                TensorOutputBinding(
                    tensor_name="probabilities",
                    column="probabilities",
                    semantic="probability",
                ),
            ),
        ),
        execution=RayExecutionPolicy(batch_size=32, concurrency=2),
        result_sink=ParquetResultSinkRequest(uri=str(workspace / "predictions")),
    )
    with connect(profile):
        result = run_inference(request)
    if result.status != "succeeded" or result.sink_receipt is None:
        raise RuntimeError(f"Batch inference failed: {result.failure}")
    expected = pq.read_table(workspace / "test", columns=["row_id", "label"])
    written = pq.read_table(workspace / "predictions").sort_by("row_id")
    if not written["row_id"].equals(expected["row_id"]):
        raise RuntimeError("Predictions must cover every test row exactly once")
    if result.output_rows not in (None, expected.num_rows):
        raise RuntimeError("The inference result must account for every test row")
    if result.sink_receipt.rows_written not in (None, expected.num_rows):
        raise RuntimeError("The write receipt reports a different row count")
    probabilities = np.asarray(written["probabilities"].to_pylist())
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    accuracy = float(
        np.mean(written["prediction"].to_numpy() == expected["label"].to_numpy())
    )
    if accuracy < 0.8:
        raise RuntimeError(
            f"Holdout accuracy {accuracy:.3f} is below the example's 0.8 floor"
        )
    write_json(
        workspace / "prediction-result.json",
        {
            "accuracy": accuracy,
            "bundle_id": result.bundle_id,
            "rows": written.num_rows,
            "receipt": result.sink_receipt.model_dump(mode="json"),
        },
    )
    print(f"Read back {written.num_rows} predictions. Holdout accuracy {accuracy:.3f}.")


def check_serving(workspace: Path, profile: ExecutionProfile) -> None:
    bundle = training_result(workspace)
    sample = pq.read_table(workspace / "test").sort_by("row_id").slice(0, 2)
    features = list(
        zip(*(sample[column].to_pylist() for column in FEATURES), strict=True)
    )
    expected = pq.read_table(workspace / "predictions").sort_by("row_id").slice(0, 2)
    request = Request(
        "http://127.0.0.1:8000/tributo-example",
        data=json.dumps({"features": features, "return_probs": True}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with connect(profile):
        app_name = start_serving(
            bundle_uri=bundle["bundle_uri"],
            role="inference",
            app_name="tributo-classification-example",
            route_prefix="/tributo-example",
        )
        try:
            with urlopen(request, timeout=30) as response:
                body = json.load(response)
        finally:
            stop_serving(app_name)
    if body["bundle_id"] != bundle["bundle_id"]:
        raise RuntimeError("The online response must identify the trained Bundle")
    np.testing.assert_allclose(
        body["predictions"], expected["probabilities"].to_pylist(), atol=1e-6
    )
    write_json(workspace / "serving-result.json", body)
    print("Online probabilities match the batch predictions for both sample rows.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=("prepare", "tune", "train", "predict", "serve", "all")
    )
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--profile", choices=("local", "cluster"), default="local")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    profile = ExecutionProfile(args.profile)
    if args.step in {"prepare", "all"}:
        prepare(workspace)
    stages = {
        "tune": tune_model,
        "train": train_model,
        "predict": predict,
        "serve": check_serving,
    }
    for name, stage in stages.items():
        if args.step in {name, "all"}:
            stage(workspace, profile)


if __name__ == "__main__":
    main()
