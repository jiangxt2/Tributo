"""Unit tests for explainability contracts and policy gates."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from tributo.data import IngestionRequest
from tributo.data.source_config import ParquetSourceConfig
from tributo.explainability.contracts import (
    ExplainabilityConfig,
    ExplainabilityRequest,
    ReferenceBinding,
    ResultPolicy,
)
from tributo.explainability.planner import ExplainabilityPlanner
from tributo.explainability.protocols import SupportDecision
from tributo.explainability.registry import ExplainerRegistry
from tributo.explainability.shap import ShapAdapter
from tributo.exporting.assembler import BundleAssembler
from tributo.exporting.capabilities import ArtifactCapability, CapabilityRegistry
from tributo.exporting.executor import RAY_PREPROCESSING_FILE
from tributo.exporting.manifest import ManifestSourceInfo
from tributo.exporting.models import (
    ArtifactFile,
    ArtifactRef,
    BundleOutputConfig,
    ExportExecutionResult,
    ExportSource,
    ExportTarget,
    LogicalArtifact,
    NodeResult,
    ProducerInfo,
)
from tributo.exporting.service import BundleExportService
from tributo.integrations.model_runtimes.explainability import (
    validate_explainability_request,
)


def _request(**updates: object) -> ExplainabilityRequest:
    values: dict[str, object] = {
        "bundle_uri": "/models/bundle",
        "input": IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"),
            engine="ray",
        ),
        "feature_columns": ("feature_a", "feature_b"),
        "result_uri": "/data/explanations",
        "request_id": "request-1",
    }
    values.update(updates)
    return ExplainabilityRequest(**values)


def test_disabled_config_is_default_and_serializable() -> None:
    config = ExplainabilityConfig()
    assert config.enabled is False
    assert config.model_dump()["backend"] == "auto"


def test_request_model_role_is_resolved_from_bundle_descriptor_by_default() -> None:
    request = _request()
    assert request.model_role is None


def test_explainer_options_round_trip_json() -> None:
    options = {"levels": [1, {"keep": True}], "label": None}
    request = _request(explainer_options=options)

    assert (
        ExplainabilityRequest.model_validate_json(
            request.model_dump_json()
        ).explainer_options
        == options
    )


@pytest.mark.parametrize(
    ("options", "error"),
    [
        pytest.param({"cutoff": float("inf")}, "finite JSON", id="non-finite"),
        pytest.param({"layer": object()}, "explainer_options", id="non-json"),
        pytest.param({"nested": {"token": "example"}}, "credentials", id="credential"),
    ],
)
def test_explainer_options_reject_nonportable_values(options, error) -> None:
    with pytest.raises(ValidationError, match=error):
        _request(explainer_options=options)


@pytest.mark.parametrize(
    ("caller_options", "effective_options", "error"),
    [
        pytest.param(
            {},
            {"threshold": float("inf")},
            "finite JSON",
            id="non-finite-component-default",
        ),
        pytest.param(
            {"payload": {"alias": "service"}},
            {"api_key": "fixture-value"},
            "credentials",
            id="credentials-after-normalization",
        ),
    ],
)
def test_planner_checks_effective_options(
    caller_options, effective_options, error
) -> None:
    class Options(BaseModel):
        model_config = ConfigDict(ser_json_inf_nan="constants")
        payload: dict[str, Any] = Field(default_factory=lambda: effective_options)

        @field_validator("payload")
        @classmethod
        def normalize(cls, value):
            return effective_options

    class Adapter(ShapAdapter):
        options_model = Options

        @classmethod
        def supports(cls, context, request):
            raise AssertionError("invalid options reached the adapter")

    registry = ExplainerRegistry()
    registry.register(Adapter)

    with pytest.raises(ValidationError, match=error):
        ExplainabilityPlanner(registry).plan(
            None, _request(explainer_options=caller_options), output_count=1
        )


def test_planner_preserves_component_normalization_and_request_fields() -> None:
    class Options(BaseModel):
        scale: int
        fallback: float | None = None

        @field_validator("scale")
        @classmethod
        def normalize(cls, value: int) -> int:
            return value + 1

    class Adapter(ShapAdapter):
        options_model = Options

        @classmethod
        def supports(cls, context, request):
            assert request.explainer_options == {"scale": 3, "fallback": None}
            return SupportDecision(supported=True)

    registry = ExplainerRegistry()
    registry.register(Adapter)
    request = _request(explainer_options={"scale": 2})

    plan = ExplainabilityPlanner(registry).plan(None, request, output_count=1)

    assert plan.request.model_dump(mode="json") == {
        **request.model_dump(mode="json"),
        "explainer_options": {"scale": 3, "fallback": None},
    }


def test_output_selection_defaults_to_all_and_is_serializable() -> None:
    request = _request()
    assert request.output_selection == "all"
    assert request.model_dump(mode="json")["output_selection"] == "all"

    predicted = _request(output_selection="predicted")
    assert predicted.output_selection == "predicted"

    with pytest.raises(ValidationError, match="output_selection"):
        _request(output_selection="unsupported")


def test_operation_store_uri_is_local_and_credential_free() -> None:
    request = _request(operation_store_uri="file:///tmp/tributo-operations")
    assert request.operation_store_uri == "file:///tmp/tributo-operations"
    with pytest.raises(ValidationError, match="operation_store_uri"):
        _request(operation_store_uri="s3://bucket/operations")


def test_force_resume_is_explicit_and_serializable() -> None:
    request = _request(force_resume=True)
    assert request.force_resume is True
    assert request.model_dump(mode="json")["force_resume"] is True


def test_model_agnostic_requires_explicit_approximation() -> None:
    with pytest.raises(ValidationError, match="allow_approximate"):
        ExplainabilityConfig(enabled=True, backend="model_agnostic")
    with pytest.raises(ValidationError, match="allow_approximate"):
        _request(backend="model_agnostic")


def test_native_tree_approximation_requires_explicit_selection_and_permission() -> None:
    allowed = _request(backend="tree", allow_approximate=True)
    assert allowed.approximate is False

    selected = _request(backend="tree", approximate=True, allow_approximate=True)
    assert ExplainabilityRequest.model_validate_json(
        selected.model_dump_json()
    ).approximate

    with pytest.raises(ValidationError, match="requires allow_approximate=true"):
        _request(backend="tree", approximate=True)
    with pytest.raises(ValidationError, match="requires native tree SHAP"):
        _request(backend="model_agnostic", approximate=True, allow_approximate=True)


def test_reference_binding_rejects_credentials_and_query() -> None:
    with pytest.raises(ValidationError, match="credentials"):
        ReferenceBinding(uri="s3://user:secret@bucket/reference.npy")
    with pytest.raises(ValidationError, match="query"):
        ReferenceBinding(uri="s3://bucket/reference.npy?signature=secret")


def test_request_rejects_top_k_larger_than_feature_limit() -> None:
    with pytest.raises(ValidationError, match="top_k"):
        _request(limits={"top_k": 4, "max_features": 2})


def test_tree_log_loss_requires_reference_and_label_column() -> None:
    reference = ReferenceBinding(uri="/data/reference.npy")
    with pytest.raises(ValidationError, match="label_column"):
        ExplainabilityConfig(
            enabled=True,
            backend="tree",
            output_target="log_loss",
            reference=reference,
        )
    with pytest.raises(ValidationError, match="label_column"):
        _request(
            backend="tree",
            output_target="log_loss",
            reference=reference,
        )


def test_auto_tree_outputs_require_reference_before_backend_selection() -> None:
    with pytest.raises(ValidationError, match="reference binding"):
        ExplainabilityConfig(
            enabled=True,
            backend="auto",
            output_target="probability",
        )


def test_label_column_is_not_an_explanation_feature() -> None:
    with pytest.raises(ValidationError, match="feature_columns"):
        _request(label_column="feature_a")


def test_tree_bundle_config_adds_a_required_xgboost_companion_target() -> None:
    config = BundleOutputConfig(
        bundle_uri="/models/bundle",
        targets=[ExportTarget(name="onnx-model", format="onnx")],
        roles={"inference": "onnx-model"},
        explainability=ExplainabilityConfig(enabled=True, backend="tree"),
    )
    assert [target.name for target in config.targets or []] == [
        "onnx-model",
        "explainability-model",
    ]
    assert config.roles["explainability_model"] == "explainability-model"


def test_tree_bundle_config_reuses_existing_native_target_as_companion() -> None:
    config = BundleOutputConfig(
        bundle_uri="/models/bundle",
        targets=[
            ExportTarget(name="onnx-model", format="onnx"),
            ExportTarget(name="native", format="ubj"),
        ],
        roles={"inference": "onnx-model"},
        explainability=ExplainabilityConfig(enabled=True, backend="tree"),
    )
    assert config.roles["explainability_model"] == "native"
    assert [target.name for target in config.targets or []] == [
        "onnx-model",
        "native",
    ]


def test_auto_bundle_config_does_not_inject_native_target_without_algorithm_context() -> (
    None
):
    config = BundleOutputConfig(
        bundle_uri="/models/bundle",
        targets=[ExportTarget(name="onnx-model", format="onnx")],
        roles={"inference": "onnx-model"},
        explainability=ExplainabilityConfig(
            enabled=True,
            backend="auto",
            allow_approximate=True,
        ),
    )
    assert [target.name for target in config.targets or []] == ["onnx-model"]


def test_core_does_not_infer_algorithm_specific_explainability_companions() -> None:
    config = BundleOutputConfig(
        bundle_uri="/models/bundle",
        targets=[ExportTarget(name="onnx-model", format="onnx")],
        roles={"inference": "onnx-model"},
        explainability=ExplainabilityConfig(
            enabled=True,
            backend="auto",
            allow_approximate=True,
        ),
    )
    prepared = BundleExportService._prepare_explainability_config(
        config, ExportSource(source_kind="xgboost_result")
    )
    assert [target.format for target in prepared.targets or []] == ["onnx"]
    assert "explainability_model" not in prepared.roles


def test_tree_bundle_preserves_wheel_owned_validation_and_explicit_role() -> None:
    config = BundleOutputConfig(
        bundle_uri="/models/bundle",
        targets=[ExportTarget(name="native", format="ubj")],
        roles={"inference": "native", "explainability_model": "native"},
        explainability=ExplainabilityConfig(enabled=True, backend="tree"),
    )

    prepared = BundleExportService._prepare_explainability_config(
        config, ExportSource(source_kind="xgboost_result")
    )

    assert prepared.targets is not None
    assert prepared.targets[0].validation == {}
    assert prepared.roles["explainability_model"] == "native"


@pytest.mark.parametrize(
    ("backend", "feature_view", "state_key", "model_column", "rejected"),
    [
        pytest.param("model_agnostic", "raw", "state", "x", True, id="explicit-raw"),
        pytest.param("auto", "raw", "state", "x", True, id="auto-raw"),
        pytest.param(
            "model_agnostic", "model_input", "state", "x", False, id="model-input"
        ),
        pytest.param(
            "model_agnostic", "raw", "label_state", "x", False, id="label-only"
        ),
        pytest.param("model_agnostic", "raw", "stateless", "x", False, id="stateless"),
        pytest.param(
            "model_agnostic", "raw", "stateless", "scaled_x", True, id="renamed-raw"
        ),
        pytest.param(
            "model_agnostic",
            "model_input",
            "stateless",
            "scaled_x",
            False,
            id="renamed-model-input",
        ),
    ],
)
def test_bundle_export_validates_raw_ray_shap(
    backend, feature_view, state_key, model_column, rejected
) -> None:
    state = {
        "ray_version": "2.59.0",
        "payload_b64": "dGVzdA==",
        "payload_type": "bytes",
    }
    fitted = {
        "kind": "ray_data",
        "raw_columns": ["x"],
        "columns": [{"name": model_column}],
        state_key: [
            {
                "name": "Normalizer",
                "args": [["x"]],
                "kwargs": {"output_columns": [model_column]},
            }
        ]
        if state_key == "stateless"
        else state,
    }
    config = BundleOutputConfig(
        bundle_uri="/models/bundle",
        targets=[ExportTarget(name="onnx-model", format="onnx")],
        roles={"inference": "onnx-model"},
        explainability=ExplainabilityConfig(
            enabled=True,
            backend=backend,
            feature_view=feature_view,
            allow_approximate=True,
            reference=ReferenceBinding(uri="/data/reference.npy"),
        ),
    )
    source = ExportSource(source_kind="dnn_result", fitted_preprocessing=fitted)
    if rejected:
        with pytest.raises(ValueError, match='feature_view="model_input"'):
            BundleExportService().export_bundle(source, config)
    else:
        assert (
            BundleExportService._prepare_explainability_config(config, source) == config
        )


def test_descriptor_can_bind_the_actual_companion_model_role() -> None:
    config = ExplainabilityConfig(enabled=True, backend="tree")
    descriptor = config.to_descriptor(
        model_roles=("explainability_model",),
        required_artifacts=("native",),
    )
    assert descriptor is not None
    assert descriptor.model_roles == ("explainability_model",)


@pytest.mark.parametrize(
    ("flavor_id", "formats", "operations", "batch", "expected_error"),
    [
        (
            "official-xgboost-native-v1",
            ("ubj",),
            ("attribution.tree-shap",),
            True,
            None,
        ),
        ("other-tree-v1", ("custom-tree",), ("attribution.tree-shap",), True, None),
        (
            "other-tree-v1",
            ("custom-tree",),
            (),
            True,
            "does not declare tree explainability",
        ),
        (
            "other-tree-v1",
            ("custom-tree",),
            ("attribution.tree-shap",),
            False,
            "does not declare tree explainability",
        ),
        (
            "other-tree-v1",
            ("other",),
            ("attribution.tree-shap",),
            True,
            "does not declare tree explainability",
        ),
        ("unknown-v1", (), (), True, "is not registered"),
    ],
)
def test_assembler_checks_tree_flavor_capability(
    tmp_path, monkeypatch, flavor_id, formats, operations, batch, expected_error
) -> None:
    artifact_format = (
        "ubj" if flavor_id == "official-xgboost-native-v1" else "custom-tree"
    )
    config = BundleOutputConfig(
        bundle_uri=str(tmp_path / "bundles"),
        targets=[ExportTarget(name="native", format=artifact_format)],
        roles={"inference": "native", "explainability_model": "native"},
        explainability=ExplainabilityConfig(enabled=True, backend="tree"),
    )
    assert [target.name for target in config.targets or []] == ["native"]
    assert config.roles["explainability_model"] == "native"
    artifact_file = ArtifactFile(
        relative_path="model.ubj",
        sha256="a" * 64,
        size_bytes=1,
        role="model",
    )
    artifact = LogicalArtifact(
        name="native",
        format=artifact_format,
        flavor_id=flavor_id,
        files=(artifact_file,),
        entrypoint="model.ubj",
        tree_digest=LogicalArtifact.compute_tree_digest((artifact_file,)),
        producer=ProducerInfo(exporter_id="xgboost-ubj-v1"),
    )
    execution = ExportExecutionResult(
        execution_id="execution-1",
        status="succeeded",
        node_results=(
            NodeResult(
                node_id="native",
                target_name="native",
                status="succeeded",
                required=True,
                publish=True,
                artifact_ref=ArtifactRef(
                    node_id="native",
                    artifact_name="native",
                    tree_digest=artifact.tree_digest,
                ),
            ),
        ),
        staged_artifacts={"native": artifact},
    )
    entries = (
        ()
        if flavor_id == "unknown-v1"
        else (
            ArtifactCapability(
                flavor_id=flavor_id,
                exporter_ids=(),
                exportable=False,
                readable=True,
                batch=batch,
                serveable=False,
                runtime_flavor_id=flavor_id,
                format_ids=formats,
                conditional_operations=operations,
            ),
        )
    )
    monkeypatch.setattr(
        "tributo.exporting.capabilities.get_default_capability_registry",
        lambda: CapabilityRegistry(entries),
    )
    kwargs = {
        "execution": execution,
        "staging_root": tmp_path,
        "bundle_uri": config.bundle_uri,
        "bundle_id": "bundle-1",
        "execution_id": "execution-1",
        "tributo_version": "1.0.0",
        "source_info": ManifestSourceInfo(source_kind="xgboost_result"),
        "roles": config.roles,
        "explainability": config.explainability,
    }
    if expected_error:
        with pytest.raises(ValueError, match=expected_error):
            BundleAssembler().assemble(**kwargs)
        return
    staged = BundleAssembler().assemble(**kwargs)
    assert staged.manifest.schema_version == 2
    assert staged.manifest.explainability is not None
    assert staged.manifest.explainability.model_roles == ("explainability_model",)
    if flavor_id != "official-xgboost-native-v1":
        return

    files = (
        artifact_file,
        ArtifactFile(
            relative_path=RAY_PREPROCESSING_FILE,
            sha256="b" * 64,
            size_bytes=1,
            role="aux",
        ),
    )
    digest = LogicalArtifact.compute_tree_digest(files)
    node = execution.node_results[0]
    kwargs["execution"] = execution.model_copy(
        update={
            "node_results": (
                node.model_copy(
                    update={
                        "artifact_ref": node.artifact_ref.model_copy(
                            update={"tree_digest": digest}
                        )
                    }
                ),
            ),
            "staged_artifacts": {
                "native": artifact.model_copy(
                    update={"files": files, "tree_digest": digest}
                )
            },
        }
    )
    for backend in ("auto", "tree"):
        kwargs["explainability"] = ExplainabilityConfig(enabled=True, backend=backend)
        with pytest.raises(ValueError, match='feature_view="model_input"'):
            BundleAssembler().assemble(**kwargs)
        kwargs["explainability"] = ExplainabilityConfig(
            enabled=True, backend=backend, feature_view="model_input"
        )
        preprocessed = BundleAssembler().assemble(**kwargs)
        validate_explainability_request(
            preprocessed.manifest, _request(backend="tree", feature_view="model_input")
        )


def test_result_policy_is_explicit_and_serializable() -> None:
    request = _request(
        result_policy=ResultPolicy(
            access_scope="project",
            privacy_level="sensitive",
            allow_sensitive_features=True,
            retention_seconds=3600,
        )
    )
    assert request.result_policy.retention_seconds == 3600
    assert request.model_dump(mode="json")["result_policy"]["access_scope"] == "project"


def test_planner_preflights_known_explanation_byte_budget() -> None:
    request = _request(limits={"max_explanation_bytes": 100})
    with pytest.raises(ValueError, match="estimated explanation output"):
        ExplainabilityPlanner.preflight_limits(
            request,
            input_rows=10,
            output_count=2,
        )


def test_planner_uses_explicit_multiclass_output_bound_and_selection() -> None:
    all_outputs = ExplainabilityPlanner.preflight_limits(
        _request(),
        input_rows=10,
        output_count=10,
    )
    predicted = ExplainabilityPlanner.preflight_limits(
        _request(output_selection="predicted"),
        input_rows=10,
        output_count=10,
    )

    assert all_outputs["estimated_output_count"] == 10
    assert all_outputs["estimated_output_rows"] == 200
    assert predicted["estimated_output_count"] == 1
    assert predicted["estimated_output_rows"] == 20


def test_planner_rejects_non_positive_output_count() -> None:
    with pytest.raises(ValueError, match="output_count"):
        ExplainabilityPlanner.preflight_limits(
            _request(),
            input_rows=10,
            output_count=0,
        )
