"""Unit tests for ONNX explainability input binding."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from pydantic import BaseModel, ConfigDict

from tributo.data import IngestionRequest
from tributo.data.source_config import ParquetSourceConfig
from tributo.explainability import executor as executor_module
from tributo.explainability.contracts import (
    ExplainabilityDescriptor,
    ExplainabilityRequest,
    FeatureAttribution,
    ReferenceBinding,
)
from tributo.explainability.executor import (
    _attempt_result_uri,
    _LeaseHeartbeat,
    _load_reference,
    _make_receipt,
    _operation_idempotency_key,
    _operation_store_for_request,
    _schema_signature,
    run_batch_explainability,
)
from tributo.explainability.protocols import (
    ExplainabilityModelBinding,
    PreparedExplainer,
    SupportDecision,
)
from tributo.explainability.registry import ExplainerRegistry
from tributo.explainability.shap import ShapAdapter
from tributo.exporting.models import ArtifactFile, LogicalArtifact, ProducerInfo
from tributo.exporting.records import InMemoryOperationStore
from tributo.inference.preprocessing import BundlePreprocessing
from tributo.integrations.model_runtimes.explainability import (
    _output_count_upper_bound as _explanation_output_count_upper_bound,
)
from tributo.integrations.model_runtimes.explainability import (
    build_onnx_inputs as _build_onnx_inputs,
)
from tributo.integrations.model_runtimes.explainability import (
    manifest_role_digest as _manifest_role_digest,
)
from tributo.integrations.model_runtimes.explainability import onnx_feature_names
from tributo.integrations.model_runtimes.explainability import (
    select_onnx_output as _select_onnx_output,
)
from tributo.integrations.model_runtimes.explainability import (
    selected_backend as _selected_backend,
)
from tributo.integrations.model_runtimes.explainability import (
    selected_model_role as _selected_model_role,
)
from tributo.integrations.model_runtimes.explainability import (
    validate_explainability_request as _validate_request_against_descriptor,
)
from tributo.integrations.storage.json_operation_store import JsonFileOperationStore
from tributo.training.features.ray_preprocessing import (
    RayFeatureColumn,
    RayFittedPreprocessing,
    RayPreprocessorStep,
)


class _UnusedSessionFactory:
    factory_id = "test.explainability-session-v1"

    def create(self, reference_provider):
        raise AssertionError(reference_provider)


def test_explainability_worker_does_not_import_concrete_model_loaders() -> None:
    path = Path(__file__).parents[2] / "src/tributo/explainability/executor.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }

    assert "tributo.exporting.runtime" not in imports
    assert "tributo.data.persistence" not in imports
    assert "tributo.integrations.sinks.parquet" not in imports
    assert "manifest_bytes" not in source
    assert "xgboost.Booster" not in source
    assert ".load_model(" not in source


def test_build_onnx_inputs_applies_ray_preprocessor_and_named_inputs() -> None:
    state = RayFittedPreprocessing(
        raw_columns=("age", "income"),
        columns=(RayFeatureColumn(name="age"), RayFeatureColumn(name="income")),
        stateless=(
            RayPreprocessorStep(
                name="PowerTransformer",
                kwargs={"columns": ["age"], "power": 2.0},
            ),
        ),
    )

    inputs = _build_onnx_inputs(
        np.asarray([[1.0, 150.0], [2.0, 200.0]], dtype=np.float32),
        input_names=("age", "income"),
        input_dtypes=(np.dtype("float32"), np.dtype("float32")),
        input_shapes=((None,), (None,)),
        feature_names=("age", "income"),
        preprocessor=BundlePreprocessing(state, state.digest),
        feature_view="raw",
    )

    np.testing.assert_allclose(inputs["age"], [1.5, 4.0])
    np.testing.assert_allclose(inputs["income"], [150.0, 200.0])


@pytest.mark.parametrize("feature_view", ["model_input", "transformed"])
def test_prepared_onnx_explanation_validates_fitted_column_order(
    feature_view: str,
) -> None:
    state = RayFittedPreprocessing(
        raw_columns=("city",),
        columns=(RayFeatureColumn(name="city_encoded", width=2),),
    )
    fitted = BundlePreprocessing(state, state.digest)
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        feature_view=feature_view,
        result_uri="/data/explanations",
        request_id="request-fitted-onnx",
    )
    input_names = ("features",)

    assert onnx_feature_names(request, input_names, fitted) == state.output_columns
    ordered = request.model_copy(update={"feature_columns": state.output_columns})
    assert onnx_feature_names(ordered, input_names, fitted) == state.output_columns
    swapped = request.model_copy(
        update={"feature_columns": tuple(reversed(state.output_columns))}
    )

    with pytest.raises(ValueError, match="fitted feature order"):
        onnx_feature_names(swapped, input_names, fitted)


def test_build_onnx_inputs_binds_generic_multi_input_by_declared_names() -> None:
    inputs = _build_onnx_inputs(
        np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        input_names=("left", "right"),
        input_dtypes=(np.dtype("float32"), np.dtype("float32")),
        input_shapes=((None,), (None,)),
        feature_names=("right", "left"),
        preprocessor=None,
        feature_view="model_input",
    )

    np.testing.assert_allclose(inputs["left"], [2.0, 4.0])
    np.testing.assert_allclose(inputs["right"], [1.0, 3.0])


def test_manifest_role_digest_reads_file_level_preprocessor_role() -> None:
    preprocessor = ArtifactFile(
        relative_path="preprocessor.json",
        sha256="a" * 64,
        size_bytes=1,
        role="preprocessor",
    )
    model = ArtifactFile(
        relative_path="model.onnx",
        sha256="b" * 64,
        size_bytes=1,
        role="model",
    )
    artifact = LogicalArtifact(
        name="model",
        format="onnx",
        flavor_id="onnx-runtime-v1",
        files=(model, preprocessor),
        entrypoint="model.onnx",
        tree_digest=LogicalArtifact.compute_tree_digest((model, preprocessor)),
        producer=ProducerInfo(exporter_id="test"),
    )

    class _Manifest:
        roles: dict[str, str] = {}
        artifacts = (artifact,)

    assert _manifest_role_digest(_Manifest(), "preprocessor") == "a" * 64


def test_load_reference_supports_npy_and_verifies_digest(tmp_path) -> None:
    reference_path = tmp_path / "reference.npy"
    np.save(reference_path, np.asarray([[1.0], [2.0]], dtype=np.float32))
    digest = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"),
            engine="ray",
        ),
        backend="model_agnostic",
        allow_approximate=True,
        reference=ReferenceBinding(uri=str(reference_path), digest=digest),
        result_uri="/data/explanations",
        request_id="request-reference",
    )

    np.testing.assert_array_equal(_load_reference(request), [[1.0], [2.0]])


def test_tree_descriptor_resolves_explainability_role_when_request_omits_role() -> None:
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        backend="tree",
        result_uri="/data/explanations",
        request_id="request-tree-default-role",
    )
    manifest = SimpleNamespace(
        roles={"inference": "onnx", "explainability_model": "native"},
        explainability=ExplainabilityDescriptor(
            adapter_id="shap-v1",
            backend="tree",
            exactness="exact",
            model_roles=("explainability_model",),
            feature_view="raw",
            output_target="model_output",
            reference_policy="optional",
        ),
    )
    assert _selected_model_role(manifest, request) == "explainability_model"
    _validate_request_against_descriptor(manifest, request)


@pytest.mark.parametrize(
    ("task_type", "field_name", "shape", "expected"),
    [
        ("classification", "probabilities", ("batch", 10), 10),
        ("classification", "probabilities", ("batch", 2), 2),
        ("regression", "prediction", ("batch", 1), 1),
    ],
)
def test_native_output_bound_comes_from_typed_manifest_signature(
    task_type: str,
    field_name: str,
    shape: tuple[str | int, ...],
    expected: int,
) -> None:
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        backend="tree",
        result_uri="/data/explanations",
        request_id="request-output-bound",
    )
    artifact = SimpleNamespace(name="native", flavor_id="external-tree-v1")
    manifest = SimpleNamespace(
        roles={"explainability_model": "native"},
        artifacts=(artifact,),
        source_info=SimpleNamespace(task_type=task_type),
        output_signature=SimpleNamespace(
            output_fields=(SimpleNamespace(name=field_name, shape=shape),)
        ),
    )

    assert (
        _explanation_output_count_upper_bound(manifest, request, native=True)
        == expected
    )


def test_native_output_bound_requires_a_fixed_typed_signature() -> None:
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        backend="tree",
        result_uri="/data/explanations",
        request_id="request-missing-output-bound",
    )
    manifest = SimpleNamespace(
        roles={"explainability_model": "native"},
        artifacts=(SimpleNamespace(name="native", flavor_id="external-tree-v1"),),
        source_info=SimpleNamespace(task_type="classification"),
        output_signature=SimpleNamespace(output_fields=()),
    )

    with pytest.raises(ValueError, match="typed probability or prediction"):
        _explanation_output_count_upper_bound(manifest, request, native=True)


def test_descriptorless_bundle_is_rejected_before_worker_loading() -> None:
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        result_uri="/data/explanations",
        request_id="request-descriptorless",
    )
    with pytest.raises(
        ValueError, match="does not declare an explainability descriptor"
    ):
        _validate_request_against_descriptor(SimpleNamespace(roles={}), request)


def test_request_operation_store_uri_is_consumed_by_executor_boundary(tmp_path) -> None:
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        operation_store_uri=str(tmp_path / "operations"),
        result_uri="/data/explanations",
        request_id="request-store-uri",
    )
    store = _operation_store_for_request(request)
    assert isinstance(store, JsonFileOperationStore)


@pytest.mark.parametrize(
    ("base_uri", "expected_prefix"),
    [
        ("/data/explanations", "/data/explanations/attempts/"),
        ("file:///data/explanations", "file:///data/explanations/attempts/"),
        ("s3://bucket/explanations", "s3://bucket/explanations/attempts/"),
    ],
)
def test_attempt_result_uri_isolated_by_lease_token(
    base_uri: str, expected_prefix: str
) -> None:
    first = _attempt_result_uri(base_uri, "lease-1")
    second = _attempt_result_uri(base_uri, "lease-2")

    assert first == expected_prefix + "lease-1"
    assert second == expected_prefix + "lease-2"
    assert first != second


def test_lease_renewal_failure_message_includes_tuning_hint() -> None:
    heartbeat = _LeaseHeartbeat(
        InMemoryOperationStore(),
        operation_id="operation-lease-message",
        idempotency_key="a" * 64,
        lease_token="lease-token",
        lease_seconds=17,
    )
    heartbeat._error = ValueError("lease expired")

    with pytest.raises(RuntimeError, match="operation_lease_seconds"):
        heartbeat.raise_if_failed()


@pytest.mark.parametrize(
    ("approximate", "binding_exactness", "expected_status"),
    [
        (False, "exact", "succeeded"),
        (True, "approximate", "succeeded"),
        (True, "approximate", "partial"),
        (True, "exact", "rejected"),
    ],
)
def test_executor_writes_every_attempt_to_its_isolated_result_uri(
    monkeypatch, approximate, binding_exactness, expected_status
) -> None:
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        result_uri="/data/explanations",
        allow_approximate=True,
        approximate=approximate,
        operation_id="operation-attempt-isolation",
        request_id="request-attempt-isolation",
    )
    descriptor = ExplainabilityDescriptor(
        adapter_id="shap-v1",
        backend="tree",
        exactness="exact",
        model_roles=("explainability_model",),
        feature_view="raw",
        output_target="model_output",
        reference_policy="optional",
    )
    model_binding = ExplainabilityModelBinding(
        bundle_id="bundle-attempt-isolation",
        bundle_digest="a" * 64,
        manifest_sha256="c" * 64,
        model_role="explainability_model",
        model_digest="d" * 64,
        preprocessor_digest=None,
        feature_map_digest=None,
        descriptor=descriptor,
        backend="tree",
        exactness=binding_exactness,
        output_count_upper_bound=1,
        session_factory=_UnusedSessionFactory(),
    )
    opened = SimpleNamespace(
        dataset=SimpleNamespace(
            count=lambda: 1,
            map_batches=lambda *args, **kwargs: args[0],
        ),
        close=lambda: None,
    )
    captured: dict[str, str] = {}

    class Resolver:
        def describe(self, _request):
            return object()

        def open(self, _selection):
            return opened

    monkeypatch.setattr(
        executor_module,
        "_safe_reference_digest",
        lambda _request, _provider: None,
    )

    class ResultStore:
        provider_id = "test-results-v1"

        def materialize(
            self,
            dataset,
            *,
            uri,
            storage_profile,
            max_bytes,
            run_id,
            plan_digest,
        ):
            del dataset, storage_profile, max_bytes, run_id, plan_digest
            captured["sink_uri"] = uri
            return SimpleNamespace(digest="b" * 64, total_bytes=10, rows=1)

        def write_receipt(self, uri, receipt, *, storage_profile):
            del receipt, storage_profile
            captured["receipt_write_uri"] = uri

        def read_receipt(self, uri, *, storage_profile):
            del uri, storage_profile
            return None

        def cleanup(self, uri, *, storage_profile):
            del uri, storage_profile

    class Models:
        provider_id = "test-models-v1"

        def resolve(self, _request):
            return model_binding

    def fake_make_receipt(**kwargs):
        captured["receipt_payload_result_uri"] = kwargs["result_uri"]
        captured["receipt_exactness"] = kwargs["exactness"]
        captured["receipt_status"] = kwargs["status"]
        return SimpleNamespace(input_rows=1, explanation_rows=1)

    monkeypatch.setattr(executor_module, "_make_receipt", fake_make_receipt)
    if expected_status == "partial":

        def fail_heartbeat(_self):
            raise RuntimeError("lease failure")

        monkeypatch.setattr(_LeaseHeartbeat, "raise_if_failed", fail_heartbeat)
    store = InMemoryOperationStore()

    def run():
        return run_batch_explainability(
            request,
            input_resolver=Resolver(),
            operation_store=store,
            model_provider=Models(),
            result_store=ResultStore(),
        )

    if expected_status == "rejected":
        with pytest.raises(ValueError, match="requires an approximate tree binding"):
            run()
        assert store.get_explainability(request.operation_id) is None
        return
    if expected_status == "partial":
        with pytest.raises(
            executor_module.ExplainabilityExecutionError, match="failed: RuntimeError"
        ) as failure:
            run()
        assert failure.value.operation_id == request.operation_id
        assert failure.value.partial_receipt is not None
    else:
        run()

    record = store.get_explainability(request.operation_id)
    assert record is not None
    assert record.status == expected_status
    assert captured["sink_uri"] == record.result_uri
    assert captured["receipt_payload_result_uri"] == record.result_uri
    assert captured["receipt_write_uri"] == record.result_uri
    assert captured["receipt_exactness"] == binding_exactness
    assert captured["receipt_status"] == expected_status
    assert record.receipt_uri == record.result_uri + "/receipt.json"
    assert record.result_uri.startswith("/data/explanations/attempts/")
    assert record.result_uri != request.result_uri


@pytest.mark.parametrize(
    ("backend", "exactness", "supported"),
    [
        ("tree", "approximate", True),
        ("tree", "exact", False),
        ("model_agnostic", "approximate", False),
    ],
)
def test_worker_checks_injected_adapter_approximate_mode(
    backend, exactness, supported
) -> None:
    class Adapter:
        api_version = 1
        adapter_id = "shap-v1"
        adapter_version = "1"

        @classmethod
        def supports(cls, context, request):
            return SupportDecision(supported=True)

        def prepare(self, context, request):
            return SimpleNamespace(backend=backend, exactness=exactness)

        def explain_batch(self, *args, **kwargs):
            raise AssertionError("not called")

        def summarize(self, *args, **kwargs):
            raise AssertionError("not called")

    registry = ExplainerRegistry()
    registry.register(Adapter)
    session = SimpleNamespace(
        context=object(), output_count_upper_bound=1, close=lambda: None
    )
    factory = SimpleNamespace(create=lambda _: session)
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        result_uri="/data/explanations",
        allow_approximate=True,
        approximate=True,
        request_id="request-injected-adapter",
    )
    if supported:
        executor_module.ExplainabilityBatchWorker(request, factory, registry, None)
    else:
        with pytest.raises(ValueError, match="did not prepare approximate tree"):
            executor_module.ExplainabilityBatchWorker(request, factory, registry, None)


@pytest.mark.parametrize(
    ("options", "allow_approximate", "binding_exactness", "error"),
    [
        pytest.param({}, False, "exact", None, id="component-defaults"),
        pytest.param({"scale": "3"}, False, "exact", None, id="normalized-options"),
        pytest.param(
            {"fast": True}, True, "approximate", None, id="allowed-approximation"
        ),
        pytest.param(
            {"fast": True},
            False,
            "approximate",
            "requires allow_approximate",
            id="unauthorized-approximation",
        ),
        pytest.param(
            {"fast": True},
            True,
            "exact",
            "does not match the Bundle binding",
            id="mismatched-binding",
        ),
        pytest.param(
            {"fast": True, "report_exact": True},
            True,
            "approximate",
            "rows do not match the prepared attribution mode",
            id="mismatched-rows",
        ),
        pytest.param(
            {"unknown": 1},
            False,
            "exact",
            "Invalid explainer_options",
            id="adapter-validates-options",
        ),
    ],
)
def test_worker_uses_and_checks_adapter_options(
    options, allow_approximate, binding_exactness, error
) -> None:
    class Options(BaseModel):
        model_config = ConfigDict(extra="forbid")
        scale: int = 2
        fast: bool = False
        report_exact: bool = False

    class Adapter:
        api_version = 1
        adapter_id = "example-v1"
        adapter_version = "1"
        options_model = Options

        @classmethod
        def supports(cls, context, request):
            assert isinstance(request.explainer_options["scale"], int)
            return SupportDecision(supported=True)

        def prepare(self, context, request):
            return PreparedExplainer(
                backend="tree",
                exactness="approximate"
                if request.explainer_options["fast"]
                else "exact",
                explain=request.explainer_options["scale"],
                feature_names=context.feature_names,
            )

        def explain_batch(
            self, prepared, batch, *, input_ids, model_digest, request, labels
        ):
            assert prepared.explain == request.explainer_options["scale"]
            return (
                FeatureAttribution(
                    input_id=input_ids[0],
                    output_id="0",
                    feature_id="feature",
                    feature_name="feature",
                    feature_view="raw",
                    contribution=float(batch[0, 0] * prepared.explain),
                    output_target=request.output_target,
                    explainer=request.explainer,
                    backend=prepared.backend,
                    exactness="exact"
                    if request.explainer_options["report_exact"]
                    else prepared.exactness,
                    model_digest=model_digest,
                ),
            )

        def summarize(self, *args, **kwargs):
            raise AssertionError("not called")

    registry = ExplainerRegistry()
    registry.register(Adapter)
    session = SimpleNamespace(
        context=SimpleNamespace(
            feature_names=("feature",),
            native_attribution_id=None,
            model_digest="a" * 64,
        ),
        output_count_upper_bound=1,
        close=lambda: None,
    )
    factory = SimpleNamespace(create=lambda _: session)
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        explainer="example",
        explainer_options=options,
        result_uri="/data/explanations",
        allow_approximate=allow_approximate,
        request_id="option-request",
    )

    def execute_batch():
        worker = executor_module.ExplainabilityBatchWorker(
            request, factory, registry, None, ("tree", binding_exactness)
        )
        return worker(pd.DataFrame({"feature": [4]}))

    if error:
        with pytest.raises(ValueError, match=error):
            execute_batch()
        return

    result = execute_batch()
    assert result["contribution"].tolist() == [4 * int(options.get("scale", 2))]
    assert result["exactness"].tolist() == [binding_exactness]


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        pytest.param(
            pa.table(
                {
                    "a": pa.array([0.0, 1.0], type=pa.float32()),
                    "b": pa.array([1.0, 0.0], type=pa.float32()),
                }
            ),
            np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            id="arrow-float",
        ),
        pytest.param(
            pa.table(
                {
                    "a": pa.array([None, 1.0], type=pa.float32()),
                    "b": pa.array([1.0, 0.0], type=pa.float32()),
                }
            ),
            np.asarray([[1.0, np.nan], [0.0, 1.0]], dtype=np.float32),
            id="nullable-arrow-float",
        ),
        pytest.param(
            pa.table({"a": [2**55, 2**55 + 1], "b": [1, 2]}),
            np.asarray([[1, 2**55], [2, 2**55 + 1]], dtype=np.int64),
            id="integer-precision",
        ),
        pytest.param(
            pa.table({"a": [1.0, 2.0], "b": ["yes", "no"]}),
            np.asarray([["yes", 1.0], ["no", 2.0]], dtype=object),
            id="float-and-text",
        ),
        pytest.param(
            pd.DataFrame({"a": [1.25], "b": [pd.Timestamp("2026-01-01")]}),
            np.asarray([[pd.Timestamp("2026-01-01"), 1.25]], dtype=object),
            id="float-and-timestamp",
        ),
        pytest.param(
            pd.DataFrame({"a": [1.25], "b": [True]}),
            np.asarray([[True, 1.25]], dtype=object),
            id="float-and-boolean",
        ),
        pytest.param(
            pa.table({"a": [1.25], "b": [2**55 + 1]}),
            np.asarray([[2**55 + 1, 1.25]], dtype=object),
            id="arrow-float-and-large-integer",
        ),
    ],
)
def test_worker_preserves_feature_values_dtypes_and_row_ids(data, expected) -> None:
    class InspectAdapter(ShapAdapter):
        @classmethod
        def supports(cls, context, request):
            return SupportDecision(supported=True)

        def prepare(self, context, request):
            return PreparedExplainer(
                backend="tree",
                exactness="exact",
                explain=None,
                feature_names=context.feature_names,
            )

        def explain_batch(self, prepared, batch, **kwargs):
            assert batch.dtype == expected.dtype
            np.testing.assert_array_equal(batch, expected)
            for row, expected_row in zip(
                batch.tolist(), expected.tolist(), strict=True
            ):
                assert tuple(map(type, row)) == tuple(map(type, expected_row))
            assert kwargs["input_ids"] == expected_ids
            return ()

    registry = ExplainerRegistry()
    registry.register(InspectAdapter)
    session = SimpleNamespace(
        context=SimpleNamespace(
            feature_names=("b", "a"),
            native_attribution_id=None,
            model_digest="a" * 64,
        ),
        output_count_upper_bound=1,
        close=lambda: None,
    )
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        feature_columns=("b", "a"),
        result_uri="/data/explanations",
        request_id="arrow-feature-request",
    )
    worker = executor_module.ExplainabilityBatchWorker(
        request, SimpleNamespace(create=lambda _: session), registry, None
    )

    frame = (
        data.to_pandas(types_mapper=pd.ArrowDtype)
        if isinstance(data, pa.Table)
        else data
    )
    expected_ids = executor_module._input_ids(frame, request, expected)
    worker(frame)


def test_receipt_and_idempotency_record_output_selection() -> None:
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        backend="tree",
        output_selection="predicted",
        result_uri="/data/explanations",
        request_id="request-output-selection",
    )
    model_binding = ExplainabilityModelBinding(
        bundle_id="bundle-output-selection",
        bundle_digest="a" * 64,
        manifest_sha256="d" * 64,
        model_role="explainability_model",
        model_digest="b" * 64,
        preprocessor_digest=None,
        feature_map_digest=None,
        descriptor=ExplainabilityDescriptor(
            adapter_id="shap-v1",
            backend="tree",
            exactness="exact",
            model_roles=("explainability_model",),
            feature_view="raw",
            output_target="model_output",
            reference_policy="optional",
        ),
        backend="tree",
        exactness="exact",
        output_count_upper_bound=1,
        session_factory=_UnusedSessionFactory(),
    )
    receipt = _make_receipt(
        model_binding=model_binding,
        request=request,
        operation_id="operation-output-selection",
        bundle_digest="a" * 64,
        selected_backend="tree",
        exactness="exact",
        input_rows=1,
        explanation_rows=2,
        result_digest="c" * 64,
        result_bytes=128,
        result_uri="/data/explanations/attempts/lease",
        status="succeeded",
        reference_provider=SimpleNamespace(),
    )
    assert receipt.output_selection == "predicted"

    all_key = _operation_idempotency_key(
        request.model_copy(update={"output_selection": "all"}),
        bundle_digest="a" * 64,
        reference_provider=SimpleNamespace(),
    )
    predicted_key = _operation_idempotency_key(
        request,
        bundle_digest="a" * 64,
        reference_provider=SimpleNamespace(),
    )
    assert all_key != predicted_key


def test_tree_approximation_selects_receipt_mode_and_preserves_old_identity() -> None:
    request = ExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        backend="tree",
        allow_approximate=True,
        result_uri="/data/explanations",
        request_id="request-attribution-mode",
    )
    manifest = SimpleNamespace(
        explainability=SimpleNamespace(backend="tree", exactness="exact")
    )
    selected = request.model_copy(update={"approximate": True})
    assert _selected_backend(manifest, request) == ("tree", "exact")
    assert _selected_backend(manifest, selected) == ("tree", "approximate")

    bundle_digest = "a" * 64
    references = SimpleNamespace()
    exact_key = _operation_idempotency_key(
        request, bundle_digest=bundle_digest, reference_provider=references
    )
    approximate_key = _operation_idempotency_key(
        selected, bundle_digest=bundle_digest, reference_provider=references
    )
    options_key = _operation_idempotency_key(
        request.model_copy(update={"explainer_options": {"scale": 2}}),
        bundle_digest=bundle_digest,
        reference_provider=references,
    )
    legacy_payload = {
        "bundle_digest": bundle_digest,
        "request": request.model_dump(
            mode="json",
            exclude={
                "approximate",
                "explainer_options",
                "operation_id",
                "operation_store_uri",
                "operation_lease_seconds",
                "force_resume",
            },
        ),
        "reference_digest": None,
        "adapter_version": "shap-v1",
    }
    legacy_key = hashlib.sha256(
        json.dumps(legacy_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert exact_key == legacy_key
    assert approximate_key != exact_key
    assert options_key != exact_key


def test_schema_signature_is_derived_from_attribution_contract() -> None:
    signature = _schema_signature()
    assert len(signature) == 64


def test_select_onnx_output_requires_explicit_semantics_for_multi_output() -> None:
    outputs = {
        "label": np.asarray([0, 1]),
        "probabilities": np.asarray([[0.8, 0.2], [0.1, 0.9]]),
    }
    selected = _select_onnx_output(
        outputs,
        ("label", "probabilities"),
        output_target="probability",
    )
    np.testing.assert_allclose(selected, outputs["probabilities"])

    with pytest.raises(ValueError, match="ambiguous"):
        _select_onnx_output(
            outputs,
            ("label", "probabilities"),
            output_target="model_output",
        )
