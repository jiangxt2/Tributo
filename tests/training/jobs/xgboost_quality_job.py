"""Verify held-out model quality through a real XGBoost Ray Job."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import re
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import ray
from ray import tune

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
from tributo.algorithms.builtin.xgboost.descriptor import XGBOOST_DESCRIPTOR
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
from tributo.training.portable_tune import PortableTuneRunner


def _write_data(
    root: Path,
    frames: dict[str, pd.DataFrame],
    *,
    single_block_roles: frozenset[str] = frozenset(),
) -> tuple[dict[str, Path], dict[str, str]]:
    paths = {}
    digests = {}
    all_ids = np.concatenate([frame["id"].to_numpy() for frame in frames.values()])
    assert len(np.unique(all_ids)) == len(all_ids), "quality splits overlap"
    for role, frame in frames.items():
        assert set(frame["label"]) == {0, 1}
        path = root / role
        path.mkdir()
        block_count = 1 if role in single_block_roles else 4
        for index, indices in enumerate(
            np.array_split(np.arange(len(frame)), block_count)
        ):
            frame.iloc[indices].to_parquet(path / f"part-{index}.parquet", index=False)
        paths[role] = path
        digests[role] = hashlib.sha256(
            frame.to_records(index=False).tobytes()
        ).hexdigest()
    return paths, digests


class _TrainingFixtureGateway(IngestionGateway):
    """Keep the tiny fixture partitioned for both real Train workers."""

    def __init__(self, block_counts: dict[str, int]) -> None:
        super().__init__()
        self._block_counts = block_counts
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
            role = Path(request.source.path).name
            block_count = self._block_counts[role]
            dataset = result.handle.dataset.repartition(block_count).materialize()
            assert dataset.num_blocks() == block_count
            self.input_blocks[role] = block_count
            result.handle = RayDataHandle(dataset)
        except BaseException:
            result.cancel()
            raise
        return result


def _training_request(
    root: Path,
    paths: dict[str, Path],
    block_counts: dict[str, int],
    training: dict[str, Any],
    *,
    max_failures: int = 0,
) -> tuple[ExecutionRequest, dict[str, IngestionInputInvocation]]:
    inputs = {
        role: IngestionInputInvocation(
            request=IngestionRequest(
                source=ParquetSourceConfig(path=str(paths[role])),
                engine="ray",
                read_options=ReadOptions(target_parallelism=block_counts[role]),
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
                "training": training,
                "ray": {
                    "storage_path": str(root / "checkpoints"),
                    "max_failures": max_failures,
                },
                "output": {"bundle_uri": str(root / "bundle")},
            },
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=2,
    )
    return request, inputs


def _train(root: Path, paths: dict[str, Path]) -> tuple[Any, dict[str, int]]:
    block_counts = {"train": 4, "validation": 4}
    request, inputs = _training_request(
        root, paths, block_counts, dict(TRAINING_OPTIONS)
    )
    gateway = _TrainingFixtureGateway(block_counts)
    result = build_algorithm_dispatcher(ingestion_gateway=gateway).execute(
        request,
        InputExecutionContext(inputs),
        resolution_context=InputResolutionContext(values=inputs),
    )
    return result, gateway.input_blocks


def _verify_empty_shard_recovery(root: Path) -> None:
    frames = {
        role: frame.iloc[:65]
        for role, frame in quality_data().items()
        if role in {"train", "validation"}
    }
    for empty_role in ("train", "validation"):
        attempt_root = root / f"recover-{empty_role}"
        attempt_root.mkdir()
        paths, _ = _write_data(
            attempt_root, frames, single_block_roles=frozenset({empty_role})
        )
        blocks = {"train": 4, "validation": 4}
        blocks[empty_role] = 1
        training = {"num_rounds": 2}
        if empty_role == "validation":
            training["checkpoint_interval_rounds"] = 1
        request, inputs = _training_request(
            attempt_root,
            paths,
            blocks,
            training,
            max_failures=int(empty_role == "validation"),
        )
        gateway = _TrainingFixtureGateway(blocks)
        print(f"XGBOOST_EMPTY_SHARD_PHASE: fit-{empty_role}", flush=True)
        result = build_algorithm_dispatcher(ingestion_gateway=gateway).execute(
            request,
            InputExecutionContext(inputs),
            resolution_context=InputResolutionContext(values=inputs),
        )
        assert gateway.input_blocks == blocks
        assert result.execution.status == "succeeded"
        receipt = result.execution_receipt
        assert receipt is not None and receipt.distributed
        assert len(receipt.workers) == 2
        assert sorted(worker.input_rows[empty_role] for worker in receipt.workers) == [
            32,
            33,
        ]
        for role, frame in frames.items():
            rows = [worker.input_rows[role] for worker in receipt.workers]
            assert min(rows) > 0 and sum(rows) == len(frame)

    # Keep Tune's experiment readback on the shared workspace while nested
    # Ray jobs manage their own runtime environment working directories.
    os.chdir(root.parent)
    tune_root = root / "recover-tune"
    tune_root.mkdir()
    _verify_tune_empty_shard_recovery(tune_root, frozenset(frames))


@contextmanager
def _small_parquet_read_blocks() -> Iterator[None]:
    """Keep the tiny Parquet files in separate Ray Data blocks."""
    context = ray.data.DataContext.get_current()
    previous_min_size = context.target_min_block_size
    context.target_min_block_size = 1
    try:
        yield
    finally:
        context.target_min_block_size = previous_min_size


class _RecoveryLoggingTuneRunner(PortableTuneRunner):
    def __init__(
        self,
        *args: Any,
        recovery_log: Path,
        separate_blocks: bool,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._recovery_log = recovery_log
        self._separate_blocks = separate_blocks

    def _trainable(self) -> Callable[[dict[str, Any]], None]:
        trainable = super()._trainable()
        recovery_log = self._recovery_log
        data_context = (
            _small_parquet_read_blocks if self._separate_blocks else nullcontext
        )

        def run_and_record_recovery(config: dict[str, Any]) -> None:
            logger = logging.getLogger("tributo.algorithms.builtin.xgboost.algorithm")
            handler = logging.FileHandler(recovery_log, mode="w", encoding="utf-8")
            handler.setLevel(logging.WARNING)
            logger.addHandler(handler)
            try:
                # The Tune actor has its own Ray Data context.
                with data_context():
                    trainable(config)
            finally:
                logger.removeHandler(handler)
                handler.close()

        return run_and_record_recovery


def _verify_tune_empty_shard_recovery(
    tune_root: Path, empty_roles: frozenset[str]
) -> None:
    frames = {
        role: frame.iloc[:65]
        for role, frame in quality_data().items()
        if role in {"train", "validation"}
    }
    paths, _ = _write_data(tune_root, frames, single_block_roles=empty_roles)
    blocks = {role: 1 if role in empty_roles else 4 for role in frames}
    request, inputs = _training_request(tune_root, paths, blocks, {"num_rounds": 2})
    # Tune uses the production dispatcher. Check the requested Parquet
    # block layout without substituting a gateway in the trial.
    with _small_parquet_read_blocks():
        for role, path in paths.items():
            ds = ray.data.read_parquet(
                str(path), override_num_blocks=blocks[role]
            ).materialize()
            actual_blocks = ds.num_blocks()
            assert actual_blocks == blocks[role], (role, blocks[role], actual_blocks)
            assert ds.count() == 65
    print(
        f"XGBOOST_EMPTY_SHARD_PHASE: tune-{'+'.join(sorted(empty_roles))}", flush=True
    )
    recovery_log = tune_root / "empty-shard-recovery.log"
    runner = _RecoveryLoggingTuneRunner(
        XGBOOST_DESCRIPTOR,
        request,
        tune.TuneConfig(
            metric="validation-logloss", mode="min", max_concurrent_trials=1
        ),
        {"model.max_depth": tune.grid_search([2])},
        InputExecutionContext(inputs),
        InputResolutionContext(values=inputs),
        recovery_log=recovery_log,
        separate_blocks=len(empty_roles) == 1,
    )
    grid = runner.run(
        run_config=tune.RunConfig(
            name="recover-tune",
            storage_path=str(tune_root / "trials"),
        )
    )
    assert len(grid) == 1 and grid[0].error is None, grid.errors
    trial = grid[0]
    assert math.isfinite(trial.metrics["validation-logloss"])
    logs = recovery_log.read_text(encoding="utf-8")
    recovered_roles = set(
        re.findall(
            r"Repartitioning XGBoost (\w+) rows after an empty worker shard", logs
        )
    )
    assert recovered_roles == empty_roles, logs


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
            _verify_empty_shard_recovery(Path(directory))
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
