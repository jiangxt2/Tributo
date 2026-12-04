"""Tests for ONNX Runtime settings during export validation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import onnxruntime as ort
import pytest

from tributo.exporting.models import (
    ArtifactFile,
    ExportSource,
    LogicalArtifact,
    ProducerInfo,
    ResolvedArtifact,
)
from tributo.integrations.validators.onnx_runtime import ONNXRuntimeValidator


def test_validate_uses_one_intra_op_thread(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", inputs=["features"], outputs=["prediction"])],
        "identity",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
    )
    payload = model.SerializeToString()
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(payload)
    files = (
        ArtifactFile(
            relative_path=model_path.name,
            sha256=hashlib.sha256(payload).hexdigest(),
            size_bytes=len(payload),
        ),
    )
    descriptor = LogicalArtifact(
        name="model",
        format="onnx",
        flavor_id="onnx-runtime-v1",
        files=files,
        entrypoint=model_path.name,
        tree_digest=LogicalArtifact.compute_tree_digest(files),
        producer=ProducerInfo(exporter_id="test-v1"),
    )
    artifact = ResolvedArtifact(descriptor, tmp_path)
    source = ExportSource(source_kind="dnn_result", model_object=object())
    validator = ONNXRuntimeValidator()

    with patch.object(
        ort, "InferenceSession", wraps=ort.InferenceSession
    ) as create_session:
        result = validator.validate(source, artifact, {}, validator.options_model())

    assert result.status == "passed"
    options = create_session.call_args.kwargs.get("sess_options")
    assert isinstance(options, ort.SessionOptions)
    assert options.intra_op_num_threads == 1
