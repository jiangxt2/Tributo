"""Exercise Bundle and user Predictor requests through Ray Jobs."""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from onnx import TensorProto, helper
from ray.job_submission import JobStatus, JobSubmissionClient

from tests.serving.bundle_fixtures import build_test_bundle
from tributo.data import IngestionRequest, ParquetSourceConfig
from tributo.inference import (
    BundleModelReference,
    InferenceRequest,
    InputBindingSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    PredictorReference,
    RayExecutionPolicy,
    TensorInputBinding,
    TensorOutputBinding,
    submit_inference_request,
)
from tributo.inference.job_runner import wait_for_job

pytestmark = pytest.mark.integration


def _bundle(root: Path) -> Path:
    graph = helper.make_graph(
        [
            helper.make_node("ArgMax", ["float_input"], ["label"], axis=1, keepdims=0),
            helper.make_node("Identity", ["float_input"], ["probabilities"]),
        ],
        "inference-test",
        [helper.make_tensor_value_info("float_input", TensorProto.FLOAT, [None, 2])],
        [
            helper.make_tensor_value_info("label", TensorProto.INT64, [None]),
            helper.make_tensor_value_info(
                "probabilities", TensorProto.FLOAT, [None, 2]
            ),
        ],
    )
    model = helper.make_model_gen_version(
        graph, opset_imports=[helper.make_opsetid("", 12)]
    )
    model_path = root / "model.onnx"
    model_path.write_bytes(model.SerializeToString())
    return build_test_bundle(
        root,
        onnx_path=str(model_path),
        input_field_shape=("batch", 2),
        output_field_shapes={"label": ("batch",), "probabilities": ("batch", 2)},
    )


@pytest.mark.parametrize("model_kind", ["bundle", "predictor"])
def test_request_runs_through_ray_jobs_and_writes_results(model_kind: str) -> None:
    if os.environ.get("TRIBUTO_DOCKER_INFERENCE_IT") != "1":
        pytest.fail("inference IT requires its owned Docker Ray cluster")
    root = Path("/workspace") / f"inference-request-{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    try:
        source = root / "input.parquet"
        pq.write_table(
            pa.table(
                {
                    "id": [0, 1],
                    "f0": pa.array([0.8, 0.2], type=pa.float32()),
                    "f1": pa.array([0.2, 0.8], type=pa.float32()),
                }
            ),
            source,
        )
        if model_kind == "bundle":
            model = BundleModelReference(uri=str(_bundle(root)))
            input_binding = InputBindingSpec(
                tensors=(
                    TensorInputBinding(
                        tensor_name="float_input", columns=("f0", "f1"), dtype="float32"
                    ),
                ),
                passthrough_columns=("id",),
            )
            output_binding = OutputBindingSpec(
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
            )
            expected = [0, 1]
        else:
            model = PredictorReference(
                factory="tests.support.inference_predictors:IncrementPredictor"
            )
            input_binding = InputBindingSpec(
                tensors=(
                    TensorInputBinding(
                        tensor_name="id", columns=("id",), single_column_mode="scalar"
                    ),
                ),
                passthrough_columns=("id",),
            )
            output_binding = OutputBindingSpec(
                tensors=(
                    TensorOutputBinding(
                        tensor_name="prediction", column="prediction", semantic="score"
                    ),
                )
            )
            expected = [1, 2]
        output = root / "output"
        request = InferenceRequest(
            model=model,
            input=IngestionRequest(
                source=ParquetSourceConfig(path=str(source)), engine="ray"
            ),
            input_binding=input_binding,
            output_binding=output_binding,
            result_sink=ParquetResultSinkRequest(uri=str(output)),
            execution=RayExecutionPolicy(batch_size=1, concurrency=1),
        )
        job_id = submit_inference_request(
            request, dashboard_url="http://127.0.0.1:8265"
        )
        result = wait_for_job(
            JobSubmissionClient("http://127.0.0.1:8265"), job_id, timeout=600
        )
        assert result["status"] == JobStatus.SUCCEEDED, result["logs"]
        rows = sorted(pq.read_table(output).to_pylist(), key=lambda row: row["id"])
        assert [row["prediction"] for row in rows] == expected
    finally:
        shutil.rmtree(root, ignore_errors=True)
