"""Tests for the first-phase custom Predictor boundary."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import TypeAdapter, ValidationError

from tributo.data.source_config import ParquetSourceConfig
from tributo.inference.base import BasePredictor
from tributo.inference.contracts import (
    ResultSinkReceipt,
    ResultSinkRequest,
)
from tributo.inference.pipeline import InferenceConfig, run_batch_inference
from tributo.integrations.sinks.legacy import build_legacy_result_sink


class _CustomPredictor(BasePredictor):
    def _load_model(self) -> None:
        self.model = object()

    def __call__(self, batch: Any) -> Any:
        return batch


def test_removed_lance_output_fails_closed() -> None:
    with pytest.raises(ValidationError, match="output_format"):
        InferenceConfig.model_validate(
            {
                "output_uri": "output",
                "model_uri": "model.onnx",
                "output_format": "lance",
            }
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("output_mode", "overwrite", id="mode"),
        pytest.param("output_data_storage_version", "2.1", id="storage-version"),
        pytest.param("output_vector_columns", [], id="vector-columns"),
    ],
)
def test_removed_lance_output_fields_fail_closed(field: str, value: Any) -> None:
    with pytest.raises(ValidationError, match=field):
        InferenceConfig.model_validate(
            {"output_uri": "output", "model_uri": "model.onnx", field: value}
        )


def test_removed_lance_sink_request_fails_closed() -> None:
    with pytest.raises(ValidationError, match="lance-v1"):
        TypeAdapter(ResultSinkRequest).validate_python(
            {"sink_id": "lance-v1", "uri": "/tmp/results"}
        )


def test_legacy_sink_factory_does_not_fallback_to_parquet() -> None:
    with pytest.raises(ValueError, match="Unsupported result format"):
        build_legacy_result_sink(
            output_format="lance",
            output_uri="output",
            output_storage_profile=None,
            legacy_s3_config={},
            output_compression="zstd",
            min_rows_per_file=None,
        )


class _Opened:
    def __init__(self, dataset: Any) -> None:
        self.dataset = dataset

    def close(self) -> None:
        pass

    def cancel(self) -> None:
        pass


def _run_with_config(config: InferenceConfig) -> tuple[Any, Any, Any]:
    dataset = MagicMock()
    dataset.map_batches.return_value = object()
    with (
        patch("ray.data.ActorPoolStrategy"),
        patch(
            "tributo.inference.input_resolver.IngestionGatewayInputResolver.describe",
            return_value=object(),
        ),
        patch(
            "tributo.inference.input_resolver.IngestionGatewayInputResolver.open",
            return_value=_Opened(dataset),
        ),
        patch(
            "tributo.integrations.sinks.parquet.ParquetResultSink.write",
            return_value=ResultSinkReceipt(
                sink_id="parquet-v1",
                result_id="a" * 64,
                uri=config.output_uri,
            ),
        ) as write,
    ):
        result = run_batch_inference(config, predictor_cls=_CustomPredictor)
    return result, dataset, write


def test_custom_predictor_non_bundle_constructor_contract() -> None:
    config = InferenceConfig(
        source=ParquetSourceConfig(path="data.parquet", columns=["feature"]),
        output_uri="output",
        model_uri="model.onnx",
    )

    result, dataset, _ = _run_with_config(config)

    assert result["status"] == "completed"
    args = dataset.map_batches.call_args
    assert args.args[0] is _CustomPredictor
    assert args.kwargs["fn_constructor_args"] == (
        "model.onnx",
        {"feature_names": ["feature"]},
    )


def test_custom_predictor_bundle_constructor_contract_is_explicit() -> None:
    config = InferenceConfig(
        source=ParquetSourceConfig(path="data.parquet", columns=["feature"]),
        output_uri="output",
        bundle_uri="bundle",
    )

    _, dataset, _ = _run_with_config(config)

    args = dataset.map_batches.call_args
    assert args.args[0] is _CustomPredictor
    assert args.kwargs["fn_constructor_args"] == (
        None,
        {"feature_names": ["feature"]},
        "bundle",
        "inference",
        False,
        None,
    )
