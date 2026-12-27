"""Typed ONNX Bundle exporter for KMeans."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    AlgorithmExecutionError,
    AlgorithmExecutionResult,
    ArtifactDraft,
    ResolvedAlgorithmPlan,
)
from tributo.algorithms.builtin.classical.unsupervised_models import (
    KMeansModel,
)


def _kmeans_onnx(model: KMeansModel, plan: ResolvedAlgorithmPlan) -> bytes:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    feature_count = len(model.feature_names)
    input_info = helper.make_tensor_value_info(
        "float_input", TensorProto.FLOAT, [None, feature_count]
    )
    labels = helper.make_tensor_value_info("label", TensorProto.INT64, [None])
    distance = helper.make_tensor_value_info("distance", TensorProto.FLOAT, [None])
    axes_batch = numpy_helper.from_array(
        np.asarray([1], dtype=np.int64), name="axes_batch"
    )
    axes_feature = numpy_helper.from_array(
        np.asarray([2], dtype=np.int64), name="axes_feature"
    )
    centers = numpy_helper.from_array(
        np.asarray(model.centers, dtype=np.float32), name="centers"
    )
    nodes = [
        helper.make_node("Unsqueeze", ["float_input", "axes_batch"], ["input_3d"]),
        helper.make_node("Unsqueeze", ["centers", "axes_zero"], ["centers_3d"]),
        helper.make_node("Sub", ["input_3d", "centers_3d"], ["delta"]),
        helper.make_node("Mul", ["delta", "delta"], ["squared"]),
        helper.make_node(
            "ReduceSum", ["squared", "axes_feature"], ["distances"], keepdims=0
        ),
        helper.make_node("ArgMin", ["distances"], ["label"], axis=1, keepdims=0),
        helper.make_node(
            "ReduceMin", ["distances", "axes_cluster"], ["distance"], keepdims=0
        ),
    ]
    initializers = [
        centers,
        axes_batch,
        axes_feature,
        numpy_helper.from_array(np.asarray([0], dtype=np.int64), name="axes_zero"),
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="axes_cluster"),
    ]
    graph = helper.make_graph(
        nodes,
        "tributo-kmeans",
        [input_info],
        [labels, distance],
        initializer=initializers,
    )
    model_proto = helper.make_model_gen_version(
        graph,
        producer_name="tributo",
        opset_imports=[helper.make_operatorsetid("", 18)],
    )
    model_proto.metadata_props.add(
        key="feature_names", value=json.dumps(model.feature_names)
    )
    model_proto.metadata_props.add(
        key="distribution_spec_digest",
        value=plan.runtime.distribution_digest or "",
    )
    model_proto.metadata_props.add(key="variant", value=model.variant)
    onnx.checker.check_model(model_proto)
    return bytes(model_proto.SerializeToString())


def _bundle_result(
    *,
    artifact: ArtifactDraft,
    model: Any,
    plan: ResolvedAlgorithmPlan,
    run_id: str | None,
    payload: bytes,
    task_type: str,
    output_schema: Sequence[Any],
    output_values: Mapping[str, object],
) -> AlgorithmExecutionResult:
    output = plan.algorithm_config.get("output")
    if not isinstance(output, Mapping):
        raise AlgorithmConfigurationError("unsupervised fit requires output config")
    bundle_uri = output.get("bundle_uri")
    if not isinstance(bundle_uri, str) or not bundle_uri:
        raise AlgorithmConfigurationError("output.bundle_uri must be non-empty")
    from tributo.exporting.models import (
        BundleOutputConfig,
        CheckpointField,
        ExportCheckpointV1,
        ExportSource,
        ExportTarget,
    )
    from tributo.exporting.service import BundleExportService

    source = ExportSource(
        source_kind="prebuilt_onnx",
        model_object=payload,
        feature_schema={"feature_names": list(model.feature_names)},
        metadata={
            "framework": "onnx",
            "framework_versions": {"onnx": "18"},
            "task_type": task_type,
            "producer_distribution": "tributo",
        },
        source_fingerprint=artifact.sha256,
        checkpoint_contract=ExportCheckpointV1(
            trainer_type=task_type,
            architecture_id=plan.resolution.algorithm,
            input_schema=(
                CheckpointField(
                    name="float_input",
                    dtype="float32",
                    shape=("batch", len(model.feature_names)),
                ),
            ),
            output_schema=tuple(output_schema),
            preprocessing={"type": "none"},
            task_type=task_type,
            framework="onnx",
            framework_version="18",
        ),
    )
    bundle = BundleExportService().export_bundle(
        source,
        BundleOutputConfig(
            bundle_uri=bundle_uri,
            storage_profile=output.get("storage_profile"),
            request_id=run_id,
            run_id=run_id,
            targets=[
                ExportTarget(
                    name="onnx-model",
                    format="onnx",
                    exporter_id="prebuilt-onnx-v1",
                )
            ],
            roles={"inference": "onnx-model"},
        ),
    )
    return AlgorithmExecutionResult(
        status="succeeded",
        outputs={
            **dict(output_values),
            "bundle_id": bundle.bundle_id,
            "bundle_uri": bundle.canonical_uri,
            "execution_id": bundle.execution_id,
            "manifest_sha256": bundle.manifest_sha256,
        },
        artifacts=(artifact,),
    )


def export_kmeans_model(
    *,
    model: KMeansModel,
    plan: ResolvedAlgorithmPlan,
    run_id: str | None = None,
) -> AlgorithmExecutionResult:
    """Export KMeans labels and distances as a typed ONNX Bundle."""
    if not isinstance(model, KMeansModel):
        raise AlgorithmExecutionError("KMeans exporter received an invalid model")
    payload = _kmeans_onnx(model, plan)
    artifact = ArtifactDraft.from_payload(
        name="model",
        kind="model",
        format="application/onnx",
        payload=payload,
    )
    from tributo.exporting.models import CheckpointField

    return _bundle_result(
        artifact=artifact,
        model=model,
        plan=plan,
        run_id=run_id,
        payload=payload,
        task_type="clustering",
        output_schema=(
            CheckpointField(name="label", dtype="int64", shape=("batch",)),
            CheckpointField(name="distance", dtype="float32", shape=("batch",)),
        ),
        output_values={
            "n_clusters": int(model.centers.shape[0]),
            "variant": model.variant,
        },
    )


__all__ = [
    "export_kmeans_model",
]
