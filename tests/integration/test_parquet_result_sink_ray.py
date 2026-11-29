"""Exercise custom prediction and Parquet results on the owned Ray cluster."""

from __future__ import annotations

import os
import uuid

import pytest
import ray
import ray.data

from tests.support.parquet_predictor import ParquetPredictor
from tributo.inference.contracts import ParquetResultSinkRequest
from tributo.integrations.sinks.parquet import ParquetResultSink

pytestmark = pytest.mark.integration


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
