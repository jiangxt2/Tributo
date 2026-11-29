"""Tests for inference/pipeline.py (InferenceConfig + JSON parsing)."""

from __future__ import annotations

import json
import logging
import sys
import tempfile
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from tributo.data.source_config import (
    ParquetSourceConfig,
    ProviderSourceConfig,
    SqlSourceConfig,
)
from tributo.exceptions import JobConfigurationError
from tributo.inference.contracts import ResultSinkReceipt
from tributo.inference.pipeline import InferenceConfig, run_inference_from_json


def _opened_input(dataset):
    opened = MagicMock()
    opened.dataset = dataset
    return opened


class TestInferenceConfig:
    """InferenceConfig Pydantic 验证测试。"""

    def test_defaults(self):
        """默认值应符合预期。"""
        cfg = InferenceConfig(
            input_uri="s3://bucket/input.parquet",
            output_uri="s3://bucket/output/",
            model_uri="s3://bucket/model.onnx",
        )
        assert cfg.batch_size == 4096
        assert cfg.concurrency == 4
        assert cfg.num_cpus_per_actor == 1.0
        assert cfg.num_gpus_per_actor == 0.0
        assert cfg.output_compression == "zstd"
        assert cfg.predictor_config == {}
        assert cfg.feature_columns == []
        # 兼容属性默认值
        assert cfg.return_probs is True
        assert cfg.prediction_column == "prediction"

    def test_removed_lance_json_output_fails_closed(self, tmp_path):
        path = tmp_path / "request.json"
        path.write_text(
            json.dumps(
                {
                    "data": {"uri": "input.parquet"},
                    "model": {"uri": "model.onnx"},
                    "output": {"uri": "results", "format": "lance"},
                }
            )
        )
        with patch("tributo.inference.pipeline.run_batch_inference") as run:
            with pytest.raises(JobConfigurationError) as error:
                run_inference_from_json(str(path))
            run.assert_not_called()

        details = json.loads(
            str(error.value).removeprefix("Invalid inference config: ")
        )
        assert any(item["loc"] == ["output", "format"] for item in details)

    def test_legacy_parquet_json_output_fields_warn(self, tmp_path):
        path = tmp_path / "request.json"
        path.write_text(
            json.dumps(
                {
                    "data": {"uri": "input.parquet"},
                    "model": {"uri": "model.onnx"},
                    "output": {
                        "uri": "results",
                        "mode": "append",
                        "data_storage_version": "2.1",
                        "vector_columns": [
                            {"name": "embedding", "dimension": 3, "dtype": "float32"}
                        ],
                    },
                }
            )
        )
        with (
            patch("tributo.inference.pipeline.run_batch_inference") as run,
            pytest.warns(DeprecationWarning, match="deprecated and ignored"),
        ):
            run_inference_from_json(str(path))

        config = run.call_args.args[0]
        assert config.output_format == "parquet"
        assert config.output_mode == "append"
        assert config.output_data_storage_version == "2.1"
        assert config.model_dump()["output_vector_columns"] == [
            {"name": "embedding", "dimension": 3, "dtype": "float32"}
        ]

    def test_frozen(self):
        """InferenceConfig 应不可变。"""
        cfg = InferenceConfig(
            input_uri="s3://bucket/in.parquet",
            output_uri="s3://bucket/out/",
            model_uri="s3://bucket/model.onnx",
        )
        with pytest.raises(ValidationError):
            cfg.batch_size = 100  # type: ignore[misc]

    def test_empty_input_path_raises(self):
        """空 input_uri 应校验失败。"""
        with pytest.raises(ValidationError):
            InferenceConfig(
                input_uri="",
                output_uri="s3://bucket/output/",
                model_uri="s3://bucket/model.onnx",
            )

    def test_empty_model_uri_raises(self):
        """空 model_uri 应校验失败。"""
        with pytest.raises(ValidationError):
            InferenceConfig(
                input_uri="s3://bucket/input.parquet",
                output_uri="s3://bucket/output/",
                model_uri="",
            )

    def test_canonical_source_rejects_legacy_fields(self):
        """Direct construction must fail fast on mixed source shapes."""
        with pytest.raises(ValidationError, match="source.columns"):
            InferenceConfig(
                source=ParquetSourceConfig(path="data.parquet"),
                output_uri="out",
                model_uri="model.onnx",
                feature_columns=["feature"],
            )

    def test_canonical_source_accepts_empty_feature_columns(self):
        """An explicit empty legacy projection is equivalent to no projection."""
        cfg = InferenceConfig(
            source=ParquetSourceConfig(path="data.parquet"),
            output_uri="out",
            model_uri="model.onnx",
            feature_columns=[],
        )
        assert isinstance(cfg.source, ParquetSourceConfig)


class TestRunInferenceFromJson:
    """run_inference_from_json 解析测试。"""

    def _write_json(self, data: dict) -> str:
        """写入临时 JSON 文件并返回路径。"""
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(data, f)
        f.close()
        return f.name

    def test_invalid_config_root_raises(self):
        """JSON 根节点非 dict 应抛出 JobConfigurationError。"""
        from tributo.inference.pipeline import run_inference_from_json

        path = self._write_json([1, 2, 3])
        with pytest.raises(JobConfigurationError, match="must be a mapping"):
            run_inference_from_json(path)

    def test_validation_error_wrapped(self):
        """Pydantic 校验失败应包装为 JobConfigurationError。"""
        from tributo.inference.pipeline import run_inference_from_json

        # 缺少必填字段
        path = self._write_json({"data": {}, "model": {}, "output": {}})
        with pytest.raises(JobConfigurationError, match="Invalid inference config"):
            run_inference_from_json(path)

    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_deprecated_field_compat(self, mock_run):
        """旧字段 input / path 应兼容解析。"""
        from tributo.inference.pipeline import run_inference_from_json

        mock_run.return_value = {"status": "completed"}
        path = self._write_json(
            {
                "data": {
                    "input": "s3://bucket/input.parquet",
                    "feature_columns": ["f0", "f1"],
                },
                "model": {"path": "s3://bucket/model.onnx"},
                "output": {"path": "s3://bucket/output/"},
            }
        )
        run_inference_from_json(path)

        call_cfg = mock_run.call_args[0][0]
        assert isinstance(call_cfg.source, ParquetSourceConfig)
        assert call_cfg.source.path == "s3://bucket/input.parquet"
        assert call_cfg.source.columns == ["f0", "f1"]
        assert call_cfg.model_uri == "s3://bucket/model.onnx"
        assert call_cfg.output_uri == "s3://bucket/output/"

    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_new_uri_fields(self, mock_run):
        """新字段 uri 应正确解析。"""
        from tributo.inference.pipeline import run_inference_from_json

        mock_run.return_value = {"status": "completed"}
        path = self._write_json(
            {
                "data": {
                    "uri": "s3://bucket/input.parquet",
                    "feature_columns": ["f0"],
                },
                "model": {"uri": "s3://bucket/model.onnx", "return_probs": False},
                "output": {
                    "uri": "s3://bucket/output/",
                    "prediction_column": "score",
                    "compression": "snappy",
                },
                "ray": {"concurrency": 8, "batch_size": 2048},
            }
        )
        run_inference_from_json(path)

        call_cfg = mock_run.call_args[0][0]
        assert isinstance(call_cfg.source, ParquetSourceConfig)
        assert call_cfg.source.path == "s3://bucket/input.parquet"
        assert call_cfg.source.columns == ["f0"]
        assert call_cfg.model_uri == "s3://bucket/model.onnx"
        assert call_cfg.predictor_config["return_probs"] is False
        assert call_cfg.predictor_config["prediction_column"] == "score"
        assert call_cfg.output_compression == "snappy"
        assert call_cfg.concurrency == 8
        assert call_cfg.batch_size == 2048

    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_legacy_source_s3_credentials_remain_source_local(self, mock_run):
        from tributo.inference.pipeline import run_inference_from_json

        mock_run.return_value = {"status": "completed"}
        path = self._write_json(
            {
                "data": {
                    "type": "s3",
                    "uri": "s3://source/input.parquet",
                    "s3": {
                        "access_key_id": "source-key",
                        "secret_access_key": "source-secret",
                    },
                },
                "model": {"uri": "s3://models/model.onnx"},
                "output": {"uri": "s3://results/output"},
            }
        )

        run_inference_from_json(path)

        call_cfg = mock_run.call_args.args[0]
        assert isinstance(call_cfg.source, ParquetSourceConfig)
        assert call_cfg.source.s3.access_key_id == "source-key"
        assert call_cfg.s3_config == {}

    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_legacy_s3_shape_preserves_uri(self, mock_run):
        """Legacy type=s3 JSON must retain its URI during normalization."""
        from tributo.inference.pipeline import run_inference_from_json

        mock_run.return_value = {"status": "completed"}
        path = self._write_json(
            {
                "data": {
                    "type": "s3",
                    "uri": "s3://bucket/input.parquet",
                },
                "model": {"uri": "model.onnx"},
                "output": {"uri": "output"},
            }
        )
        run_inference_from_json(path)

        source = mock_run.call_args.args[0].source
        assert isinstance(source, ParquetSourceConfig)
        assert source.path == "s3://bucket/input.parquet"

    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_legacy_doris_preserves_parquet_semantics(self, mock_run, caplog):
        """Unsupported historical SQL types must not silently change routing."""
        from tributo.inference.pipeline import run_inference_from_json

        mock_run.return_value = {"status": "completed"}
        path = self._write_json(
            {
                "data": {
                    "type": "doris",
                    "uri": "s3://bucket/input.parquet",
                },
                "model": {"uri": "model.onnx"},
                "output": {"uri": "output"},
            }
        )
        with caplog.at_level(logging.WARNING, logger="tributo.inference.pipeline"):
            run_inference_from_json(path)

        source = mock_run.call_args.args[0].source
        assert isinstance(source, ParquetSourceConfig)
        assert "preserves historical Parquet semantics" in caplog.text

    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_legacy_clickhouse_shape_is_normalized(self, mock_run):
        """Nested legacy ClickHouse fields should become SqlSourceConfig."""
        from tributo.inference.pipeline import run_inference_from_json

        mock_run.return_value = {"status": "completed"}
        path = self._write_json(
            {
                "data": {
                    "type": "clickhouse",
                    "clickhouse": {
                        "host": "clickhouse.local",
                        "database": "analytics",
                        "user": "reader",
                        "password": "secret",
                        "sql": "SELECT * FROM events",
                    },
                },
                "model": {"uri": "model.onnx"},
                "output": {"uri": "output"},
            }
        )
        run_inference_from_json(path)

        source = mock_run.call_args.args[0].source
        assert isinstance(source, SqlSourceConfig)
        assert source.dialect == "clickhouse"
        assert source.host == "clickhouse.local"
        assert source.sql == "SELECT * FROM events"

    @patch("ray.data.ActorPoolStrategy")
    @patch("tributo.integrations.sinks.parquet.ParquetResultSink.write")
    @patch("tributo.inference.input_resolver.IngestionGatewayInputResolver.open")
    @patch("tributo.inference.input_resolver.IngestionGatewayInputResolver.describe")
    def test_batch_pipeline_loads_canonical_source(
        self, mock_describe, mock_open, mock_write, mock_pool, tmp_path
    ):
        """Inference routes input and output through Data and Sink boundaries."""
        from tributo.inference.pipeline import run_batch_inference

        dataset = MagicMock()
        predicted = MagicMock()
        dataset.map_batches.return_value = predicted
        selection = object()
        mock_describe.return_value = selection
        mock_open.return_value = _opened_input(dataset)
        mock_write.return_value = ResultSinkReceipt(
            sink_id="parquet-v1",
            result_id="a" * 64,
            uri=str(tmp_path / "output"),
        )

        class Predictor:
            pass

        config = InferenceConfig(
            source=ParquetSourceConfig(
                path="data.parquet",
                columns=["feature"],
            ),
            output_uri=str(tmp_path / "output"),
            model_uri="model.onnx",
        )
        result = run_batch_inference(config, predictor_cls=Predictor)

        request = mock_describe.call_args.args[0]
        assert request.source == config.source
        assert request.engine == "tributo.ray_data"
        assert request.storage_profile is None
        assert request.transforms.steps[0].columns == ("feature",)
        mock_open.assert_called_once_with(selection)
        mock_open.return_value.close.assert_called_once_with()
        mock_open.return_value.cancel.assert_not_called()
        dataset.map_batches.assert_called_once()
        assert mock_write.call_args.args[0] is predicted
        assert mock_write.call_args.args[1].uri == str(tmp_path / "output")
        assert result["input_path"] == "data.parquet"
        assert result["rows_written"] is None
        mock_pool.assert_called_once()

    @patch("ray.data.ActorPoolStrategy")
    @patch("tributo.integrations.sinks.parquet.ParquetResultSink.write")
    @patch("tributo.inference.input_resolver.IngestionGatewayInputResolver.open")
    @patch("tributo.inference.input_resolver.IngestionGatewayInputResolver.describe")
    def test_batch_pipeline_close_failure_preserves_committed_result(
        self,
        mock_describe,
        mock_open,
        mock_write,
        mock_pool,
        caplog: pytest.LogCaptureFixture,
        tmp_path,
    ):
        from tributo.inference.pipeline import run_batch_inference

        del mock_pool
        dataset = MagicMock()
        dataset.map_batches.return_value = dataset
        mock_describe.return_value = object()
        opened = _opened_input(dataset)
        opened.close.side_effect = RuntimeError("cleanup detail")
        mock_open.return_value = opened
        mock_write.return_value = ResultSinkReceipt(
            sink_id="parquet-v1",
            result_id="a" * 64,
            uri=str(tmp_path / "output"),
        )

        class Predictor:
            pass

        config = InferenceConfig(
            source=ParquetSourceConfig(
                path="data.parquet",
                columns=["feature"],
            ),
            output_uri=str(tmp_path / "output"),
            model_uri="model.onnx",
        )

        with caplog.at_level(logging.WARNING, logger="tributo.inference.pipeline"):
            result = run_batch_inference(config, predictor_cls=Predictor)

        assert result["status"] == "completed"
        opened.close.assert_called_once_with()
        opened.cancel.assert_not_called()
        assert "RuntimeError" in caplog.text
        assert "cleanup detail" not in caplog.text

    @patch("ray.data.ActorPoolStrategy")
    @patch("tributo.integrations.sinks.parquet.ParquetResultSink.write")
    @patch("tributo.inference.input_resolver.IngestionGatewayInputResolver.open")
    @patch("tributo.inference.input_resolver.IngestionGatewayInputResolver.describe")
    def test_canonical_source_credentials_do_not_flow_to_model_or_sink(
        self, mock_describe, mock_open, mock_write, mock_pool, caplog
    ):
        from tributo.data.base import S3Config
        from tributo.inference.pipeline import run_batch_inference

        del mock_pool
        dataset = MagicMock()
        dataset.map_batches.return_value = dataset
        mock_describe.return_value = object()
        mock_open.return_value = _opened_input(dataset)
        mock_write.return_value = ResultSinkReceipt(
            sink_id="parquet-v1",
            result_id="a" * 64,
            uri="s3://result/output",
        )

        class Predictor:
            pass

        source = ParquetSourceConfig(
            path="s3://source/input.parquet",
            columns=["feature"],
            s3=S3Config(
                access_key_id="source-key",
                secret_access_key="source-secret",
            ),
        )
        config = InferenceConfig(
            source=source,
            output_uri="s3://result/output",
            model_uri="s3://model/model.onnx",
        )

        with caplog.at_level(logging.WARNING, logger="tributo.inference.pipeline"):
            run_batch_inference(config, predictor_cls=Predictor)

        predictor_config = dataset.map_batches.call_args.kwargs["fn_constructor_args"][
            1
        ]
        assert "s3_config" not in predictor_config
        assert mock_write.call_args.args[1].storage_profile is None
        ingestion_request = mock_describe.call_args.args[0]
        assert ingestion_request.source == source
        assert ingestion_request.storage_profile is None
        assert "source-only" in caplog.text
        assert "model.storage_profile" in caplog.text
        assert "output.storage_profile" in caplog.text
        assert "source-key" not in caplog.text
        assert "source-secret" not in caplog.text

    @patch("ray.data.ActorPoolStrategy")
    @patch("tributo.integrations.sinks.parquet.ParquetResultSink.write")
    @patch("tributo.inference.input_resolver.IngestionGatewayInputResolver.open")
    @patch("tributo.inference.input_resolver.IngestionGatewayInputResolver.describe")
    def test_legacy_flat_s3_config_warns_in_compatibility_window(
        self, mock_describe, mock_open, mock_write, mock_pool
    ):
        from tributo.inference.pipeline import run_batch_inference

        del mock_pool
        dataset = MagicMock()
        dataset.map_batches.return_value = dataset
        mock_describe.return_value = object()
        mock_open.return_value = _opened_input(dataset)
        mock_write.return_value = ResultSinkReceipt(
            sink_id="parquet-v1",
            result_id="a" * 64,
            uri="s3://output/results",
        )

        class Predictor:
            pass

        config = InferenceConfig(
            input_uri="s3://input/data.parquet",
            output_uri="s3://output/results",
            model_uri="s3://models/model.onnx",
            feature_columns=["feature"],
            s3_config={
                "access_key_id": "legacy-key",
                "secret_access_key": "legacy-secret",
            },
        )

        with pytest.warns(DeprecationWarning, match="independent"):
            run_batch_inference(config, predictor_cls=Predictor)

        predictor_config = dataset.map_batches.call_args.kwargs["fn_constructor_args"][
            1
        ]
        assert predictor_config["s3_config"]["access_key_id"] == "legacy-key"
        assert mock_write.call_args.args[1].storage_profile == "legacy-flat-s3-config"
        ingestion_request = mock_describe.call_args.args[0]
        opened_source = ingestion_request.source
        assert isinstance(opened_source, ParquetSourceConfig)
        assert opened_source.path == "s3://input/data.parquet"
        assert ingestion_request.storage_profile is None

    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_canonical_source(self, mock_run):
        """Canonical source JSON should reach the pipeline unchanged."""
        from tributo.inference.pipeline import run_inference_from_json

        mock_run.return_value = {"status": "completed"}
        path = self._write_json(
            {
                "source": {
                    "provider": "tributo.parquet",
                    "uri": "s3://bucket/input.parquet",
                    "options": {"columns": ["f0", "f1"]},
                },
                "model": {"uri": "s3://bucket/model.onnx"},
                "output": {"uri": "s3://bucket/output/"},
            }
        )
        run_inference_from_json(path)

        call_cfg = mock_run.call_args.args[0]
        assert isinstance(call_cfg.source, ProviderSourceConfig)
        assert call_cfg.source.options == {"columns": ["f0", "f1"]}

    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_canonical_source_rejects_legacy_data_fields(self, mock_run):
        """Canonical and legacy data fields must not be mixed."""
        from tributo.inference.pipeline import run_inference_from_json

        path = self._write_json(
            {
                "source": {
                    "provider": "tributo.parquet",
                    "uri": "s3://bucket/input.parquet",
                },
                "data": {"feature_columns": ["f0"]},
                "model": {"uri": "s3://bucket/model.onnx"},
                "output": {"uri": "s3://bucket/output/"},
            }
        )
        with pytest.raises(JobConfigurationError, match="source.columns"):
            run_inference_from_json(path)
        mock_run.assert_not_called()


if __name__ == "__main__":
    sys.exit(pytest.main(["-sv", __file__]))


class TestInferenceConfigBundleEntry:
    """E3: bundle_uri 作为稳定模型入口的校验。"""

    def test_bundle_uri_alone_valid(self):
        """仅 bundle_uri 应通过校验。"""
        cfg = InferenceConfig(
            source=ParquetSourceConfig(path="s3://bucket/input.parquet"),
            output_uri="s3://bucket/output/",
            bundle_uri="/models/bundle",
        )
        assert cfg.bundle_uri == "/models/bundle"
        assert cfg.model_role == "inference"
        assert cfg.unsafe_model is False

    def test_bundle_uri_and_model_uri_mutually_exclusive(self):
        """bundle_uri 与 model_uri 同时提供应 fail-fast。"""
        with pytest.raises(ValidationError, match="exactly one"):
            InferenceConfig(
                source=ParquetSourceConfig(path="s3://bucket/input.parquet"),
                output_uri="s3://bucket/output/",
                model_uri="s3://bucket/model.onnx",
                bundle_uri="/models/bundle",
            )

    def test_neither_model_entry_raises(self):
        """model_uri 与 bundle_uri 都不提供应 fail-fast。"""
        with pytest.raises(ValidationError, match="exactly one"):
            InferenceConfig(
                source=ParquetSourceConfig(path="s3://bucket/input.parquet"),
                output_uri="s3://bucket/output/",
            )

    def test_legacy_model_uri_still_valid(self):
        """仅 model_uri 的旧配置继续有效（compat）。"""
        cfg = InferenceConfig(
            source=ParquetSourceConfig(path="s3://bucket/input.parquet"),
            output_uri="s3://bucket/output/",
            model_uri="s3://bucket/model.onnx",
        )
        assert cfg.model_uri == "s3://bucket/model.onnx"
        assert cfg.bundle_uri is None


class TestRunInferenceJsonBundleEntry:
    """run_inference_from_json 的 bundle 模型入口解析。"""

    def _write_json(self, data: dict) -> str:
        """写入临时 JSON 文件并返回路径。"""
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(data, f)
        f.close()
        return f.name

    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_bundle_uri_parsed(self, mock_run):
        """model.bundle_uri 应解析进 InferenceConfig。"""
        from tributo.inference.pipeline import run_inference_from_json

        mock_run.return_value = {"status": "completed"}
        path = self._write_json(
            {
                "source": {
                    "type": "parquet",
                    "path": "s3://bucket/input.parquet",
                },
                "model": {
                    "bundle_uri": "/models/bundle",
                    "role": "inference",
                    "unsafe": True,
                },
                "output": {"uri": "s3://bucket/output/"},
            }
        )
        run_inference_from_json(path)

        call_cfg = mock_run.call_args[0][0]
        assert call_cfg.bundle_uri == "/models/bundle"
        assert call_cfg.model_role == "inference"
        assert call_cfg.unsafe_model is True
        assert call_cfg.model_uri is None


class TestUnsafeStrictParsing:
    """E3 fix: unsafe 配置必须严格布尔解析，禁止字符串绕过。"""

    def _write_json(self, data: dict) -> str:
        """写入临时 JSON 文件并返回路径。"""
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(data, f)
        f.close()
        return f.name

    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_unsafe_false_string_is_false(self, mock_run):
        """ "unsafe": "false" 必须解析为 False（不能 bool() 字符串）。"""
        from tributo.inference.pipeline import run_inference_from_json

        mock_run.return_value = {"status": "completed"}
        path = self._write_json(
            {
                "source": {
                    "type": "parquet",
                    "path": "s3://bucket/input.parquet",
                },
                "model": {"bundle_uri": "/models/bundle", "unsafe": "false"},
                "output": {"uri": "s3://bucket/output/"},
            }
        )
        run_inference_from_json(path)
        call_cfg = mock_run.call_args[0][0]
        assert call_cfg.unsafe_model is False

    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_unsafe_true_string_is_true(self, mock_run):
        """ "unsafe": "true" 解析为 True。"""
        from tributo.inference.pipeline import run_inference_from_json

        mock_run.return_value = {"status": "completed"}
        path = self._write_json(
            {
                "source": {
                    "type": "parquet",
                    "path": "s3://bucket/input.parquet",
                },
                "model": {"bundle_uri": "/models/bundle", "unsafe": "true"},
                "output": {"uri": "s3://bucket/output/"},
            }
        )
        run_inference_from_json(path)
        call_cfg = mock_run.call_args[0][0]
        assert call_cfg.unsafe_model is True

    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_unsafe_garbage_rejected(self, mock_run):
        """非法布尔值应校验失败（fail-fast）。"""
        from tributo.inference.pipeline import run_inference_from_json

        path = self._write_json(
            {
                "source": {
                    "type": "parquet",
                    "path": "s3://bucket/input.parquet",
                },
                "model": {"bundle_uri": "/models/bundle", "unsafe": "garbage"},
                "output": {"uri": "s3://bucket/output/"},
            }
        )
        with pytest.raises(JobConfigurationError, match="Invalid inference config"):
            run_inference_from_json(path)
        mock_run.assert_not_called()


class TestStrictJsonEnvelope:
    """Unknown JSON fields fail closed without echoing sensitive input."""

    def _write_json(self, data: dict) -> str:
        file = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(data, file)
        file.close()
        return file.name

    @pytest.mark.parametrize(
        ("section", "field"),
        [
            (None, "unknown_top_level"),
            ("model", "unknown_model_option"),
            ("output", "unknown_output_option"),
            ("ray", "unknown_ray_option"),
        ],
    )
    @patch("tributo.inference.pipeline.run_batch_inference")
    def test_unknown_fields_are_rejected_at_every_envelope_level(
        self, mock_run, section: str | None, field: str
    ) -> None:
        from tributo.inference.pipeline import run_inference_from_json

        secret = "must-not-leak"
        payload = {
            "data": {"uri": "input.parquet"},
            "model": {"bundle_uri": "/models/bundle"},
            "output": {"uri": "output"},
            "ray": {},
        }
        target = payload if section is None else payload[section]
        target[field] = secret
        path = self._write_json(payload)

        with pytest.raises(JobConfigurationError, match=field) as error:
            run_inference_from_json(path)

        assert secret not in str(error.value)
        mock_run.assert_not_called()
