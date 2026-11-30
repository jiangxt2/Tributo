"""Exercise the fitted training-to-batch path in an existing Ray Job."""

from __future__ import annotations

import json
import os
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
from tributo.exporting.executor import FITTED_PREPROCESSING_FILE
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
from tributo.integrations.algorithm_inputs import (
    INGESTION_RESOLVER_ID,
    IngestionInputInvocation,
)
from tributo.training.features.fitted import FittedPreprocessing


def main() -> None:
    ray.init(address="auto")
    root = Path(os.environ["TRIBUTO_DISTRIBUTED_GATE_ROOT"])
    root.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "f0": np.arange(32, dtype=float),
            "city": ["a" if index % 2 == 0 else "b" for index in range(32)],
            "label": np.arange(32) % 2,
            "entity_id": np.arange(32),
        }
    )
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
                        "unknown": "error",
                    },
                ],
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
    with BundleReader().open_artifact(bundle_uri, role="inference") as artifact:
        state = FittedPreprocessing.model_validate_json(
            artifact.path_for(FITTED_PREPROCESSING_FILE).read_bytes()
        )
    model_features = ("f0", "city__onehot_0", "city__onehot_1", "city__onehot_2")
    assert state.output_columns == model_features
    assert state.features[1].categories == ("a", "b", "missing")
    inference_frame = frame[["f0", "city", "entity_id"]].copy()
    inference_frame.loc[0, "city"] = None
    raw_path = root / "raw.parquet"
    inference_frame.to_parquet(raw_path, index=False)
    prepared_path = root / "prepared.parquet"
    state.transform_batch(inference_frame).to_parquet(prepared_path, index=False)
    outputs = []
    for mode, path in (("raw", raw_path), ("prepared", prepared_path)):
        preprocessing = (
            PreprocessingInput(mode="raw", raw_columns=("f0", "city"))
            if mode == "raw"
            else PreprocessingInput(mode="prepared", state_sha256=state.digest)
        )
        result = run_inference(
            InferenceRequest(
                model=BundleModelReference(uri=bundle_uri),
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
    ray.shutdown()


if __name__ == "__main__":
    main()
