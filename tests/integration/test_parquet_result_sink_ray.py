"""Exercise custom prediction and Parquet results on the owned Ray cluster."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import NoReturn

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import ray
import ray.data

from tests.support.parquet_predictor import ParquetPredictor
from tributo.data import IngestionRequest, ParquetSourceConfig
from tributo.inference import (
    InferenceRequest,
    InputBindingSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    PredictorReference,
    RayExecutionPolicy,
    TensorInputBinding,
    TensorOutputBinding,
    run_inference,
)
from tributo.integrations.sinks.parquet import ParquetResultSink

pytestmark = pytest.mark.integration


class FailingPredictor:
    def __init__(self, marker: str) -> None:
        self._marker = Path(marker)

    def predict(self, inputs: dict[str, np.ndarray]) -> NoReturn:
        self._marker.write_text(str(os.getpid()), encoding="utf-8")
        raise PermissionError("private predictor failure on Ray worker")

    def close(self) -> None:
        pass


def test_custom_predictor_writes_parquet_through_gateway() -> None:
    if os.environ.get("TRIBUTO_DOCKER_INFERENCE_IT") != "1":
        pytest.fail("Inference integration requires the owned Docker Ray cluster")
    ray.init(address="auto")
    try:
        output = f"/workspace/tributo-work/parquet-sink-{uuid.uuid4().hex}"
        dataset = ray.data.from_items([{"id": 1, "value": 2}, {"id": 2, "value": 3}])
        predicted = dataset.map_batches(
            ParquetPredictor, batch_format="pyarrow", concurrency=1
        )
        receipt = ParquetResultSink().write(
            predicted,
            ParquetResultSinkRequest(uri=output),
            run_id="parquet-integration",
            plan_digest="a" * 64,
        )
        assert receipt.sink_id == "parquet-v1"
        rows = sorted(
            ray.data.read_parquet(output).take_all(), key=lambda row: row["id"]
        )
        assert rows == [{"id": 1, "prediction": 3}, {"id": 2, "prediction": 4}]
    finally:
        ray.shutdown()


def test_opt_in_keeps_worker_failure_at_parquet_sink_structured() -> None:
    if os.environ.get("TRIBUTO_DOCKER_INFERENCE_IT") != "1":
        pytest.fail("Inference integration requires the owned Docker Ray cluster")
    root = Path("/workspace") / f"inference-failure-{uuid.uuid4().hex}"
    root.mkdir()
    source = root / "input.parquet"
    marker = root / "worker-pid"
    pq.write_table(pa.table({"id": [1]}), source)
    request = InferenceRequest(
        model=PredictorReference(
            factory=("tests.integration.test_parquet_result_sink_ray:FailingPredictor"),
            options={"marker": str(marker)},
        ),
        input=IngestionRequest(
            source=ParquetSourceConfig(path=str(source)), engine="ray"
        ),
        input_binding=InputBindingSpec(
            tensors=(TensorInputBinding(tensor_name="id", columns=("id",)),)
        ),
        output_binding=OutputBindingSpec(
            tensors=(
                TensorOutputBinding(
                    tensor_name="prediction", column="prediction", semantic="score"
                ),
            )
        ),
        result_sink=ParquetResultSinkRequest(uri=str(root / "output")),
        execution=RayExecutionPolicy(batch_size=1, concurrency=1),
    )

    ray.init(address="auto")
    try:
        result = run_inference(request, passthrough_exceptions=True)
    finally:
        ray.shutdown()

    assert result.status == "failed"
    assert result.failure is not None
    assert result.failure.phase == "materialization"
    assert result.failure.code == "inference_materialization_failed"
    assert marker.read_text(encoding="utf-8").strip().isdigit()
    assert result.ingestion_receipt is not None
    assert result.sink_receipt is None
    assert result.retryable is False
    assert "private predictor failure on Ray worker" not in result.model_dump_json()
