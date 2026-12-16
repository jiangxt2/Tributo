"""Exercise the fitted training-to-batch path in an existing Ray Job."""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import ray

from tributo.algorithms import build_algorithm_dispatcher
from tributo.algorithms.api import (
    AlgorithmOperation,
    AlgorithmRequest,
    ExecutionRequest,
    InputBinding,
)
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.data import IngestionRequest, ParquetSourceConfig
from tributo.exporting.bundle_reader import BundleReader
from tributo.exporting.executor import FITTED_PREPROCESSING_FILE, RAY_PREPROCESSING_FILE
from tributo.inference import (
    BundleModelReference,
    InferenceRequest,
    InputBindingSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    PreprocessingInput,
    RayExecutionPolicy,
    TensorInputBinding,
    TensorOutputBinding,
    run_inference,
)
from tributo.inference.preprocessing import BundlePreprocessing
from tributo.integrations.algorithm_inputs import (
    INGESTION_RESOLVER_ID,
    IngestionInputInvocation,
)
from tributo.training.features.fitted import FittedPreprocessing
from tributo.training.features.ray_preprocessing import RayFittedPreprocessing


def main() -> None:
    ray.init(address="auto")
    root = Path(os.environ["TRIBUTO_DISTRIBUTED_GATE_ROOT"])
    try:
        _run_fitted_case(root / "ray-data", legacy=False)
        _run_fitted_case(root / "legacy", legacy=True)
    finally:
        ray.shutdown()


def _run_fitted_case(root: Path, *, legacy: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "f0": np.arange(32, dtype=float),
            "city": ["a" if index % 2 == 0 else "b" for index in range(32)],
            "label": np.arange(32) % 2,
            "entity_id": np.arange(32),
        }
    )
    frame.loc[0, "city"] = None
    source = root / "training.parquet"
    frame.to_parquet(source, index=False)
    ingestion = IngestionRequest(
        source=ParquetSourceConfig(path=str(source)), engine="ray"
    )
    values = {"test.training": IngestionInputInvocation(request=ingestion)}
    request = ExecutionRequest(
        algorithm_request=AlgorithmRequest(
            algorithm="third_party_binary_linear",
            operation=AlgorithmOperation.FIT,
            input_binding=InputBinding(
                name="train",
                resolver_id=INGESTION_RESOLVER_ID,
                reference="test.training",
                feature_names=("f0", "city"),
                label_name="label",
            ),
            algorithm_config={
                "model": {"input_features": 4},
                "loss": {},
                "optimizer": {"learning_rate": 0.1},
                "metrics": {},
                "training": {"epochs": 1, "batch_size": 8, "seed": 7},
                "ray": {"max_failures": 0, "storage_path": str(root / "ray")},
                "output": {"bundle_uri": str(root / "bundles")},
            },
            preprocessing={
                "model_input_order": "fitted",
                "features": [
                    {
                        "kind": "numeric",
                        "name": "f0",
                        "impute": "mean",
                        "scale": "standard",
                    },
                    {
                        "kind": "categorical",
                        "name": "city",
                        "impute": "constant",
                        "fill_value": "missing",
                        "encoding": "one_hot",
                        "unknown": "ignore",
                    },
                ],
            }
            if legacy
            else {
                "kind": "ray_data",
                "steps": [
                    {
                        "name": "SimpleImputer",
                        "kwargs": {
                            "columns": ["city"],
                            "strategy": "constant",
                            "fill_value": "missing",
                        },
                    },
                    {"name": "StandardScaler", "args": [["f0"]]},
                    {
                        "name": "OneHotEncoder",
                        "kwargs": {
                            "columns": ["city"],
                            "output_columns": ["city_encoded"],
                        },
                    },
                ],
                "output_columns": ["f0", "city_encoded"],
            },
        ),
        profile="cluster",
        worker_count=1,
    )
    trained = build_algorithm_dispatcher().execute(
        request,
        InputExecutionContext(values),
        resolution_context=InputResolutionContext(values=values),
    )
    assert trained.execution.status == "succeeded"
    bundle_uri = str(trained.execution.outputs["bundle_uri"])
    state_file = FITTED_PREPROCESSING_FILE if legacy else RAY_PREPROCESSING_FILE
    state_model = FittedPreprocessing if legacy else RayFittedPreprocessing
    with BundleReader().open_artifact(bundle_uri, role="inference") as artifact:
        state = state_model.model_validate_json(
            artifact.path_for(state_file).read_bytes()
        )
    encoded = "city__onehot_" if legacy else "city_encoded__"
    model_features = ("f0", *(f"{encoded}{index}" for index in range(3)))
    assert state.output_columns == model_features
    inference_frame = frame[["f0", "city", "entity_id"]].copy()
    inference_frame.loc[0, "city"] = None
    raw_path = root / "raw.parquet"
    inference_frame.to_parquet(raw_path, index=False)
    prepared_path = root / "prepared.parquet"
    prepared_frame = pd.DataFrame(
        BundlePreprocessing(state, state.digest, unsafe=not legacy).transform(
            inference_frame
        )
    )
    prepared_frame["entity_id"] = inference_frame["entity_id"]
    prepared_frame.to_parquet(prepared_path, index=False)
    outputs = []
    for mode, path in (("raw", raw_path), ("prepared", prepared_path)):
        preprocessing = (
            PreprocessingInput(mode="raw", raw_columns=("f0", "city"))
            if mode == "raw"
            else PreprocessingInput(mode="prepared", state_sha256=state.digest)
        )
        result = run_inference(
            InferenceRequest(
                model=BundleModelReference(
                    uri=bundle_uri, unsafe=(mode == "raw" and not legacy)
                ),
                input=IngestionRequest(
                    source=ParquetSourceConfig(path=str(path)), engine="ray"
                ),
                input_binding=InputBindingSpec(
                    tensors=(
                        TensorInputBinding(
                            tensor_name="features",
                            columns=model_features,
                            dtype="float32",
                        ),
                    ),
                    passthrough_columns=("entity_id",),
                ),
                output_binding=OutputBindingSpec(
                    tensors=(
                        TensorOutputBinding(
                            tensor_name="output",
                            column="score",
                            semantic="score",
                            squeeze_singleton=True,
                        ),
                    )
                ),
                result_sink=ParquetResultSinkRequest(uri=str(root / f"result-{mode}")),
                preprocessing=preprocessing,
                execution=RayExecutionPolicy(concurrency=1),
            )
        )
        assert result.status == "succeeded", result.failure
        outputs.append(
            ray.data.read_parquet(result.sink_receipt.uri)
            .to_pandas()
            .sort_values("entity_id")
        )
    np.testing.assert_array_equal(outputs[0]["entity_id"], outputs[1]["entity_id"])
    np.testing.assert_allclose(
        outputs[0]["score"], outputs[1]["score"], rtol=1e-6, atol=1e-6
    )
    print(
        "FITTED_PREPROCESSING_RESULT: "
        + json.dumps(
            {"result": "passed", "rows": len(outputs[0]), "state_sha256": state.digest}
        )
    )


def run_builtin_matrix(names: list[str]) -> None:
    from tests.support.ray_preprocessing import train_with_ray_preprocessing
    from tests.training.jobs.tune_objectives_gate_job import write_input
    from tributo.algorithms.api import ExecutionProfile
    from tributo.algorithms.core import LocalRuntimeOptions, RayRuntimeManager

    root = Path(os.environ["TRIBUTO_DISTRIBUTED_GATE_ROOT"])
    root.mkdir(parents=True, exist_ok=True)
    input_path = write_input(root)
    manager = RayRuntimeManager(
        default_local_options=LocalRuntimeOptions(num_cpus=6, num_gpus=0)
    )
    failures = []
    with manager.open(ExecutionProfile.LOCAL):
        for name in names:
            case_root = root / name
            case_root.mkdir(exist_ok=True)
            try:
                bundle, state = train_with_ray_preprocessing(
                    name, case_root, input_path, worker_count=2, runtime_manager=manager
                )
            except Exception:
                failures.append(name)
                traceback.print_exc()
                continue
            print("RAY_PREPROCESSING_RESULT:", name, state.digest, bundle, flush=True)
    if failures:
        raise AssertionError(f"Ray preprocessing failed for: {failures}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--builtins"] and sys.argv[2:]:
        run_builtin_matrix(sys.argv[2:])
    else:
        main()
