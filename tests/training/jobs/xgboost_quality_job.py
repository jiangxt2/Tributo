"""Verify held-out model quality through a real XGBoost Ray Job."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import ray

from tests.support.core_wheel import assert_core_wheel_runtime
from tests.support.xgboost_quality import (
    FEATURE_NAMES,
    MODEL_PARAMS,
    QUALITY_THRESHOLDS,
    TRAINING_OPTIONS,
    assert_quality,
    quality_data,
    quality_metrics,
)
from tributo.algorithms import (
    AlgorithmOperation,
    AlgorithmRequest,
    ExecutionProfile,
    ExecutionRequest,
    InputBinding,
    InputBindingSet,
    build_algorithm_dispatcher,
)
from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost
from tributo.algorithms.builtin.xgboost.native import OfficialXGBoostNativeFlavor
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.data import (
    IngestionGateway,
    IngestionOpenResult,
    IngestionRequest,
    IngestionRuntimeContext,
    ParquetSourceConfig,
    RayDataHandle,
    ReadOptions,
)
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


def _write_data(
    root: Path, frames: dict[str, pd.DataFrame]
) -> tuple[dict[str, Path], dict[str, str]]:
    paths = {}
    digests = {}
    all_ids = np.concatenate([frame["id"].to_numpy() for frame in frames.values()])
    assert len(np.unique(all_ids)) == len(all_ids), "quality splits overlap"
    for role, frame in frames.items():
        assert set(frame["label"]) == {0, 1}
        path = root / role
        path.mkdir()
        for index, indices in enumerate(np.array_split(np.arange(len(frame)), 4)):
            frame.iloc[indices].to_parquet(path / f"part-{index}.parquet", index=False)
        paths[role] = path
        digests[role] = hashlib.sha256(
            frame.to_records(index=False).tobytes()
        ).hexdigest()
    return paths, digests


class _TrainingFixtureGateway(IngestionGateway):
    """Keep the tiny fixture partitioned for both real Train workers."""

    def __init__(self) -> None:
        super().__init__()
        self.input_blocks: dict[str, int] = {}

    def open(
        self,
        request: IngestionRequest,
        runtime_context: IngestionRuntimeContext | None = None,
    ) -> IngestionOpenResult:
        result = super().open(request, runtime_context)
        try:
            assert isinstance(result.handle, RayDataHandle)
            assert isinstance(request.source, ParquetSourceConfig)
            # The reader may coalesce small files despite its parallelism hint.
            # Fix the test layout before Train reserves its worker resources.
            dataset = result.handle.dataset.repartition(4).materialize()
            block_count = dataset.num_blocks()
            assert block_count == 4
            self.input_blocks[Path(request.source.path).name] = block_count
            result.handle = RayDataHandle(dataset)
        except BaseException:
            result.cancel()
            raise
        return result


def _train(root: Path, paths: dict[str, Path]) -> tuple[Any, dict[str, int]]:
    inputs = {
        role: IngestionInputInvocation(
            request=IngestionRequest(
                source=ParquetSourceConfig(path=str(paths[role])),
                engine="ray",
                read_options=ReadOptions(target_parallelism=4),
            )
        )
        for role in ("train", "validation")
    }
    request = ExecutionRequest(
        algorithm_request=AlgorithmRequest(
            algorithm="xgboost",
            operation=AlgorithmOperation.FIT,
            input_binding=InputBindingSet(
                bindings=tuple(
                    InputBinding(
                        name=role,
                        resolver_id=INGESTION_RESOLVER_ID,
                        reference=role,
                        feature_names=FEATURE_NAMES,
                        label_name="label",
                    )
                    for role in inputs
                )
            ),
            algorithm_config={
                "data": {"label_col": "label"},
                "model": dict(MODEL_PARAMS),
                "training": dict(TRAINING_OPTIONS),
                "ray": {"storage_path": str(root / "checkpoints")},
                "output": {"bundle_uri": str(root / "bundle")},
            },
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=2,
    )
    gateway = _TrainingFixtureGateway()
    result = build_algorithm_dispatcher(ingestion_gateway=gateway).execute(
        request,
        InputExecutionContext(inputs),
        resolution_context=InputResolutionContext(values=inputs),
    )
    return result, gateway.input_blocks


def _infer(
    root: Path,
    source: Path,
    bundle: BundleRef,
    role: str,
    test: pd.DataFrame,
    expected: np.ndarray,
) -> dict[str, Any]:
    destination = root / f"predictions-{role}"
    request = InferenceRequest(
        model=BundleModelReference.from_bundle_ref(bundle, role=role),
        input=IngestionRequest(
            source=ParquetSourceConfig(path=str(source)), engine="ray"
        ),
        input_binding=InputBindingSpec(
            tensors=(
                TensorInputBinding(
                    tensor_name="float_input", columns=FEATURE_NAMES, dtype="float32"
                ),
            ),
            passthrough_columns=("id",),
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
            )
        ),
        result_sink=ParquetResultSinkRequest(uri=str(destination)),
        execution=RayExecutionPolicy(batch_size=127, concurrency=2),
    )
    result = run_inference(request)
    assert result.status == "succeeded", result.model_dump(mode="json")
    assert result.bundle_id == bundle.bundle_id
    assert result.manifest_sha256 == bundle.manifest_sha256
    actual = pq.read_table(destination).to_pandas().sort_values("id")
    assert actual["id"].is_unique
    np.testing.assert_array_equal(actual["id"].to_numpy(), test["id"].to_numpy())
    probabilities = np.stack(actual["probabilities"].to_numpy())
    np.testing.assert_allclose(probabilities, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(actual["prediction"], expected.argmax(axis=1))
    metrics = quality_metrics(test["label"].to_numpy(), probabilities[:, 1])
    assert_quality(metrics)
    return {
        "sample_count": len(actual),
        "unique_ids": int(actual["id"].nunique()),
        "metrics": metrics,
        "max_probability_difference": float(np.max(np.abs(probabilities - expected))),
        "result": result.model_dump(mode="json"),
    }


def _verify(root: Path) -> dict[str, Any]:
    frames = quality_data()
    paths, data_digests = _write_data(root, frames)
    print("XGBOOST_QUALITY_PHASE: training", flush=True)
    trained, input_blocks = _train(root, paths)
    assert input_blocks == {"train": 4, "validation": 4}
    assert trained.execution.status == "succeeded"
    receipt = trained.execution_receipt
    assert receipt is not None
    assert len(receipt.workers) == 2
    assert {worker.rank for worker in receipt.workers} == {0, 1}
    assert all(worker.world_size == 2 for worker in receipt.workers)
    for role in ("train", "validation"):
        assert sum(worker.input_rows[role] for worker in receipt.workers) == len(
            frames[role]
        )
    worker_digests = {worker.model_state_digest for worker in receipt.workers}
    assert len(worker_digests) == 1
    metadata = dict(trained.execution.metrics)
    assert metadata["best_iteration"] + 1 == metadata["model_rounds"]
    assert metadata["model_rounds"] <= metadata["training_rounds"]
    outputs = trained.execution.outputs
    bundle = BundleRef(
        canonical_uri=outputs["bundle_uri"],
        bundle_id=outputs["bundle_id"],
        manifest_sha256=outputs["manifest_sha256"],
    )
    reader = BundleReader()
    manifest = reader.read_manifest(bundle)
    assert {"inference", "native"} <= set(manifest.roles)
    test = frames["test"].sort_values("id")
    with reader.open_artifact(bundle, role="native") as artifact:
        model_digest = hashlib.sha256(artifact.entrypoint_path.read_bytes()).hexdigest()
        assert worker_digests == {model_digest}
        native = OfficialXGBoostNativeFlavor().load(
            artifact, role="native", architecture_id="xgboost"
        )
        expected = native.predict(
            {"float_input": test[list(FEATURE_NAMES)].to_numpy(dtype=np.float32)}
        )["probabilities"]
    reference_metrics = quality_metrics(test["label"].to_numpy(), expected[:, 1])
    assert_quality(reference_metrics)
    predictions = {}
    for role in ("inference", "native"):
        print(f"XGBOOST_QUALITY_PHASE: batch-{role}", flush=True)
        predictions[role] = _infer(root, paths["test"], bundle, role, test, expected)
    return {
        "status": "succeeded",
        "cluster_nodes": sum(node["Alive"] for node in ray.nodes()),
        "worker_count": len(receipt.workers),
        "workers": [worker.to_dict() for worker in receipt.workers],
        "data": {
            "feature_names": list(FEATURE_NAMES),
            "split_rows": {role: len(frame) for role, frame in frames.items()},
            "training_input_blocks": input_blocks,
            "sha256": data_digests,
        },
        "training": {
            key: metadata[key]
            for key in (
                "training_rounds",
                "model_rounds",
                "best_iteration",
                "best_score",
                "selection_metric",
                "maximize",
                "model_state_digest",
            )
        },
        "bundle": bundle.model_dump(mode="json"),
        "thresholds": dict(QUALITY_THRESHOLDS),
        "reference_metrics": reference_metrics,
        "predictions": predictions,
    }


def main() -> None:
    assert_core_wheel_runtime()
    versions = {
        "python": platform.python_version(),
        **validate_xgboost(),
        **{
            name: importlib.metadata.version(name)
            for name in (
                "ray",
                "numpy",
                "pandas",
                "pyarrow",
                "onnxruntime",
                "scikit-learn",
            )
        },
    }
    result_path = Path(os.environ["TRIBUTO_XGBOOST_QUALITY_RESULT"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="xgboost-quality-", dir=result_path.parent
    ) as directory:
        ray.init(address="auto")
        try:
            result = _verify(Path(directory))
            assert os.environ.get("RAY_TRAIN_V2_ENABLED") == "1"
        finally:
            ray.shutdown()
    result.update(
        versions=versions,
        core_wheel_sha256=os.environ["TRIBUTO_CORE_WHEEL_SHA256"],
    )
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("XGBOOST_QUALITY_RESULT: " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
