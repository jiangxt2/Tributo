"""E3 contract tests for the shared BundleModelLoader / BundleModelRuntime.

Covers: serveable flavor support matrix consistency, explicit role
selection, flavor routing, unsupported flavors, dependency and factory
fail-fast, security gates (pickle / remote code), empty-signature
rejection with unsafe compat, model signature validation, and the
runtime's idempotent close contract (close-after-load, exception close).
"""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from tests.serving.bundle_fixtures import build_test_bundle
from tributo._common.dependencies import (
    DependencySpec,
    DependencyState,
    DependencyStatus,
)
from tributo.exceptions import (
    JobConfigurationError,
    ModelLoadError,
    ModelSchemaMismatchError,
    UnsupportedArtifactFormat,
)
from tributo.exporting.bundle_reader import BundleReader
from tributo.exporting.capabilities import (
    ArtifactCapability,
    CapabilityRegistry,
    get_default_capability_registry,
)
from tributo.exporting.manifest import ExportManifest
from tributo.exporting.models import BundleRef, PluginLoadDiagnostic, ResolvedArtifact
from tributo.exporting.registries import (
    ExportRegistry,
    FlavorRegistry,
    ModelFactoryRegistry,
)
from tributo.exporting.runtime import (
    DEFAULT_ROLE,
    FLAVOR_SUPPORT_MATRIX,
    SECURITY_MODE_PICKLE,
    SECURITY_MODE_SAFE,
    SERVEABLE_FLAVOR_MATRIX,
    BundleModel,
    BundleModelFlavor,
    BundleModelLoader,
    BundleModelRuntime,
    BundleReaderLike,
    FlavorSupportEntry,
)
from tributo.integrations.flavors.onnx_runtime import ONNXRuntimeFlavor
from tributo.util.annotations import get_stability

_ONNX_CLASSIFIER_FIXTURE = (
    Path(__file__).resolve().parents[1] / "fixtures" / "bundle-runtime-classifier.json"
)


def _write_onnx_classifier_fixture(tmp_path: Path) -> str:
    descriptor = json.loads(_ONNX_CLASSIFIER_FIXTURE.read_text(encoding="utf-8"))
    payload = base64.b64decode(descriptor["model_base64"], validate=True)
    assert hashlib.sha256(payload).hexdigest() == descriptor["sha256"]
    path = tmp_path / "runtime-classifier.onnx"
    path.write_bytes(payload)
    return str(path)


# ── Fakes ──────────────────────────────────────────────────────────────────────


class _EchoModel:
    """In-memory model: label + probabilities outputs, like the ONNX
    fixture (label:int64, probabilities:float32).  Never touches bundle
    files."""

    input_names = ("float_input",)
    output_names = ("label", "probabilities")
    input_dtypes: tuple[str, ...] = ("float32",)
    output_dtypes = ("int64", "float32")
    input_shapes: tuple[tuple[int | None, ...], ...] = ((None, 2),)
    output_shapes: tuple[tuple[int | None, ...], ...] = ((None,), (None, 2))

    def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        x = inputs["float_input"]
        return {
            "label": (x.sum(axis=1) > 0).astype(np.int64),
            "probabilities": x + 1,
        }


class _EchoFlavor:
    """Fake flavor registered under onnx-runtime-v1 for runtime-logic tests."""

    api_version = 1
    flavor_id = "onnx-runtime-v1"
    supported_formats = ("onnx",)
    batch_supported = True
    serveable = True
    security_mode = SECURITY_MODE_SAFE
    signature_required = True
    required_dependencies: tuple[str, ...] = ()

    def load(
        self,
        artifact: Any,
        *,
        role: str,
        unsafe: bool = False,
        architecture_id: str | None = None,
    ) -> BundleModel:
        del artifact, role, unsafe, architecture_id
        return _EchoModel()


class _RebuildFlavor(_EchoFlavor):
    """Flavor that rebuilds via ModelFactoryRegistry using the manifest's
    ``architecture_id`` (passed by the runtime, not guessed)."""

    def load(
        self,
        artifact: Any,
        *,
        role: str,
        unsafe: bool = False,
        architecture_id: str | None = None,
    ) -> BundleModel:
        from tributo.exporting.registries import ModelFactoryRegistry

        # The runtime passes the manifest's architecture_id; rebuilding
        # through the registry must fail fast when no factory exists.
        assert architecture_id is not None
        factory_cls = ModelFactoryRegistry().get(architecture_id)
        factory_cls()
        return _EchoModel()


class _EchoFactory:
    """Test factory proving architecture routing reaches a discovered class."""

    api_version = 1
    architecture_id = "test-dnn-v1"

    def build(self, model_config: dict[str, Any]) -> _EchoModel:
        del model_config
        return _EchoModel()


class _FactoryRebuildFlavor(_EchoFlavor):
    """Flavor that obtains its model skeleton from the factory registry."""

    def load(
        self,
        artifact: Any,
        *,
        role: str,
        unsafe: bool = False,
        architecture_id: str | None = None,
    ) -> BundleModel:
        del artifact, role, unsafe
        from tributo.exporting.registries import build_factory_registry

        assert architecture_id == "test-dnn-v1"
        factory_cls = build_factory_registry().get(architecture_id)
        model = factory_cls().build({})
        assert isinstance(model, BundleModel)
        return model


def _loader(flavor: type[Any] = _EchoFlavor) -> BundleModelLoader:
    registry = FlavorRegistry()
    registry.register(flavor)
    return BundleModelLoader(flavor_registry=registry)


def _loader_for_model(model: BundleModel) -> BundleModelLoader:
    class _ModelFlavor(_EchoFlavor):
        def load(
            self,
            artifact: Any,
            *,
            role: str,
            unsafe: bool = False,
            architecture_id: str | None = None,
        ) -> BundleModel:
            del artifact, role, unsafe, architecture_id
            return model

    return _loader(_ModelFlavor)


# ── Serveable flavor support matrix ───────────────────────────────────────────


class TestFlavorSupportMatrix:
    """Matrix rows must resolve to real loaders with matching ids."""

    def test_matrix_loader_paths_resolve(self) -> None:
        """每行 loader import 路径可解析，且 flavor_id 与类声明一致。"""
        import importlib

        assert SERVEABLE_FLAVOR_MATRIX, "matrix must not be empty"
        for entry in SERVEABLE_FLAVOR_MATRIX:
            assert entry.loader is not None
            module_name, _, attr = entry.loader.partition(":")
            module = importlib.import_module(module_name)
            cls = getattr(module, attr)
            assert cls.flavor_id == entry.flavor_id

    def test_matrix_flavors_are_registered(self) -> None:
        """矩阵中的 flavor 必须能在默认 FlavorRegistry 中路由。"""
        from tributo.exporting.runtime import _build_flavor_registry

        registry = _build_flavor_registry()
        for entry in SERVEABLE_FLAVOR_MATRIX:
            assert entry.flavor_id in registry.list_all()

    def test_matrix_entry_point_consistency(self) -> None:
        """pyproject entry-point 与矩阵一致（onnx-runtime-v1）。"""
        from importlib.metadata import entry_points

        flavors = entry_points(group="tributo.model_flavors")
        ep_names = {ep.name for ep in flavors}
        matrix_ids = {e.flavor_id for e in SERVEABLE_FLAVOR_MATRIX}
        assert matrix_ids.issubset(ep_names), (
            f"matrix flavors {matrix_ids - ep_names} missing from entry points"
        )

    def test_onnx_runtime_is_safe_and_signature_required(self) -> None:
        """onnx-runtime-v1 行声明 safe 安全模式与 typed signature 要求。"""
        (entry,) = [
            e for e in SERVEABLE_FLAVOR_MATRIX if e.flavor_id == "onnx-runtime-v1"
        ]
        assert entry.security_mode == SECURITY_MODE_SAFE
        assert entry.signature_required is True
        assert "onnxruntime" in entry.dependencies
        assert entry.verticals == ()
        assert entry.trainer_types == ()
        assert entry.producer_ids == ("torch-onnx-v1",)

    def test_capability_matrix_does_not_infer_execution_from_readability(
        self,
    ) -> None:
        entries = {entry.flavor_id: entry for entry in FLAVOR_SUPPORT_MATRIX}

        assert entries["onnx-runtime-v1"].exportable is True
        assert entries["onnx-runtime-v1"].readable is True
        assert entries["onnx-runtime-v1"].batch_inference_capable is True
        assert entries["onnx-runtime-v1"].online_serveable is True
        assert entries["safetensors-v1"].exportable is True
        assert entries["safetensors-v1"].readable is True
        assert entries["safetensors-v1"].batch_inference_capable is False
        assert entries["safetensors-v1"].online_serveable is False


# ── Role selection ─────────────────────────────────────────────────────────────


class TestRoleSelection:
    """BundleModelLoader 显式 role 契约。"""

    def test_default_role_is_frozen_inference(self) -> None:
        """便捷默认值只能冻结为 inference。"""
        assert DEFAULT_ROLE == "inference"

    def test_explicit_role_loads(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path)
        runtime = _loader().open(str(bundle), role="inference")
        assert runtime.role == "inference"
        runtime.close()

    def test_unknown_role_fails_fast(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path)
        with pytest.raises(JobConfigurationError, match="Role 'serve' not found"):
            _loader().open(str(bundle), role="serve")

    def test_expected_manifest_digest_is_checked_before_artifact_open(
        self, tmp_path: Path
    ) -> None:
        bundle = build_test_bundle(tmp_path)
        reader = BundleReader()
        registry = FlavorRegistry()
        registry.register(_EchoFlavor)
        loader = BundleModelLoader(bundle_reader=reader, flavor_registry=registry)

        with patch.object(
            reader, "open_artifact", wraps=reader.open_artifact
        ) as opened:
            with pytest.raises(ModelLoadError, match="digest mismatch"):
                loader.open(
                    str(bundle),
                    expected_manifest_sha256="f" * 64,
                )

        opened.assert_not_called()

    def test_expected_manifest_digest_accepts_exact_published_bytes(
        self, tmp_path: Path
    ) -> None:
        bundle = build_test_bundle(tmp_path)
        digest = hashlib.sha256((bundle / "manifest.json").read_bytes()).hexdigest()

        runtime = _loader().open(str(bundle), expected_manifest_sha256=digest)

        runtime.close()


# ── Flavor routing & gates ─────────────────────────────────────────────────────


class TestFlavorRouting:
    """flavor_id 是唯一路由键；format/猜测不作为加载依据。"""

    @pytest.mark.parametrize("use_case", ["batch", "serving"])
    def test_fitted_preprocessing_cannot_be_silently_skipped(
        self, tmp_path: Path, use_case: str
    ) -> None:
        from tributo.exporting.executor import FITTED_PREPROCESSING_FILE

        bundle = build_test_bundle(
            tmp_path, extra_files={FITTED_PREPROCESSING_FILE: ("aux", b"{}")}
        )
        with pytest.raises(UnsupportedArtifactFormat, match="not yet connected"):
            _loader().open(str(bundle), use_case=use_case)

    def test_flavor_id_routes_to_loader(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path, flavor_id="onnx-runtime-v1")
        runtime = _loader().open(str(bundle), role="inference")
        try:
            result = runtime.predict(
                {"float_input": np.array([[1.0, 2.0]], dtype=np.float32)}
            )
            np.testing.assert_allclose(result["probabilities"], [[2.0, 3.0]])
        finally:
            runtime.close()

    def test_unsupported_flavor_fails_fast(self, tmp_path: Path) -> None:
        """注册但不在 serveable matrix 的 flavor 必须显式拒绝。"""
        bundle = build_test_bundle(tmp_path, flavor_id="safetensors-v1")

        class _SafetensorsFlavor(_EchoFlavor):
            flavor_id = "safetensors-v1"

        with pytest.raises(
            UnsupportedArtifactFormat, match="online serving capability"
        ):
            _loader(_SafetensorsFlavor).open(str(bundle), role="inference")

    def test_unregistered_flavor_fails_fast(self, tmp_path: Path) -> None:
        """无 loader 注册的 flavor：JobConfigurationError 列出可用项。"""
        bundle = build_test_bundle(tmp_path, flavor_id="torch-export-v1")
        with pytest.raises(
            UnsupportedArtifactFormat, match="online serving capability"
        ):
            _loader().open(str(bundle), role="inference")

    def test_declared_format_must_be_supported_by_flavor(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path)
        manifest_path = bundle / "manifest.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload["artifacts"][0]["format"] = "ubj"
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(UnsupportedArtifactFormat, match="accepts only"):
            _loader().open(str(bundle), role="inference")

    def test_missing_dependency_fails_fast(self, tmp_path: Path) -> None:
        """声明了缺失依赖的 flavor：ModelLoadError + 安装提示。"""
        bundle = build_test_bundle(tmp_path)

        class _MissingDepFlavor(_EchoFlavor):
            required_dependencies = ("definitely-not-a-real-module-xyz",)

        with pytest.raises(ModelLoadError, match="missing dependencies"):
            _loader(_MissingDepFlavor).open(str(bundle), role="inference")

    def test_dependency_check_uses_unified_probe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Runtime dependency checks must delegate to the shared probe layer."""
        bundle = build_test_bundle(tmp_path)

        class _MissingDepFlavor(_EchoFlavor):
            required_dependencies = ("missing-runtime-dependency",)

        observed: list[str] = []

        def _probe(spec: DependencySpec) -> DependencyStatus:
            observed.append(spec.import_name)
            return DependencyStatus(spec, DependencyState.MISSING)

        monkeypatch.setattr("tributo.exporting.runtime.probe_dependency", _probe)
        with pytest.raises(ModelLoadError, match="missing dependencies"):
            _loader(_MissingDepFlavor).open(str(bundle), role="inference")
        assert observed[-1] == "missing-runtime-dependency"

    def test_missing_model_factory_fails_fast(self, tmp_path: Path) -> None:
        """重建型 flavor 收到 manifest 的 architecture_id，缺 factory 时结构化失败。"""
        bundle = build_test_bundle(tmp_path, architecture_id="dnn")
        with pytest.raises(JobConfigurationError, match="Unknown architecture"):
            _loader(_RebuildFlavor).open(str(bundle), role="inference")

    def test_loader_rebuilds_through_discovered_factory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """architecture_id is routed through the real factory registry path."""
        import tributo.plugin

        monkeypatch.setattr(
            tributo.plugin,
            "discover_model_factory_plugins",
            lambda: [_EchoFactory],
        )
        bundle = build_test_bundle(tmp_path, architecture_id="test-dnn-v1")
        runtime = _loader(_FactoryRebuildFlavor).open(str(bundle), role="inference")
        try:
            result = runtime.predict(
                {"float_input": np.array([[1.0, 2.0]], dtype=np.float32)}
            )
            np.testing.assert_allclose(result["probabilities"], [[2.0, 3.0]])
        finally:
            runtime.close()


class TestActualPredictionOutputValidation:
    """Every prediction validates returned ndarray metadata and row identity."""

    def test_output_dtype_is_validated_after_predict(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path)

        class _WrongDtype(_EchoModel):
            def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
                outputs = super().predict(inputs)
                outputs["probabilities"] = outputs["probabilities"].astype(np.float64)
                return outputs

        runtime = _loader_for_model(_WrongDtype()).open(str(bundle))
        with pytest.raises(ModelSchemaMismatchError, match="dtype"):
            runtime.predict({"float_input": np.array([[1.0, 2.0]], dtype=np.float32)})
        runtime.close()

    def test_output_rank_is_validated_after_predict(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path)

        class _WrongRank(_EchoModel):
            def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
                outputs = super().predict(inputs)
                outputs["probabilities"] = outputs["probabilities"].reshape(-1)
                return outputs

        runtime = _loader_for_model(_WrongRank()).open(str(bundle))
        with pytest.raises(ModelSchemaMismatchError, match="rank"):
            runtime.predict({"float_input": np.array([[1.0, 2.0]], dtype=np.float32)})
        runtime.close()

    def test_output_fixed_dimension_is_validated_after_predict(
        self, tmp_path: Path
    ) -> None:
        bundle = build_test_bundle(tmp_path)

        class _WrongShape(_EchoModel):
            def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
                rows = inputs["float_input"].shape[0]
                return {
                    "label": np.zeros(rows, dtype=np.int64),
                    "probabilities": np.zeros((rows, 3), dtype=np.float32),
                }

        runtime = _loader_for_model(_WrongShape()).open(str(bundle))
        with pytest.raises(ModelSchemaMismatchError, match="fixed dimension"):
            runtime.predict({"float_input": np.array([[1.0, 2.0]], dtype=np.float32)})
        runtime.close()

    def test_output_row_count_must_match_input_batch(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path)

        class _WrongRows(_EchoModel):
            def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
                rows = inputs["float_input"].shape[0]
                return {
                    "label": np.zeros(max(0, rows - 1), dtype=np.int64),
                    "probabilities": np.zeros((rows, 2), dtype=np.float32),
                }

        runtime = _loader_for_model(_WrongRows()).open(str(bundle))
        with pytest.raises(ModelSchemaMismatchError, match="input batch"):
            runtime.predict(
                {"float_input": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)}
            )
        runtime.close()


class TestSecurityGate:
    """pickle / remote-code 默认拒绝，unsafe 显式开启。"""

    def test_unsafe_flavor_refused_by_default(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path)

        class _PickleFlavor(_EchoFlavor):
            security_mode = SECURITY_MODE_PICKLE

        with pytest.raises(UnsupportedArtifactFormat, match="refusing to load"):
            _loader(_PickleFlavor).open(str(bundle), role="inference")

    def test_unsafe_flavor_loads_with_unsafe_flag(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path)

        class _PickleFlavor(_EchoFlavor):
            security_mode = SECURITY_MODE_PICKLE

        runtime = _loader(_PickleFlavor).open(
            str(bundle), role="inference", unsafe=True
        )
        runtime.close()


# ── Signature validation ───────────────────────────────────────────────────────


class TestSignatureValidation:
    """可服务 role 必须非空 typed signature；空签名仅 unsafe compat。"""

    def test_empty_signature_refused_by_default(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path, with_signature=False)
        with pytest.raises(
            UnsupportedArtifactFormat,
            match="published without the typed input/output contract",
        ):
            _loader().open(str(bundle), role="inference")

    def test_empty_signature_loads_with_unsafe_flag(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path, with_signature=False)
        runtime = _loader().open(str(bundle), role="inference", unsafe=True)
        try:
            result = runtime.predict(
                {"float_input": np.array([[1.0, 1.0]], dtype=np.float32)}
            )
            assert "probabilities" in result
        finally:
            runtime.close()

    def test_matrix_dependency_superset_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The matrix may document dependencies beyond flavor internals."""
        import tributo.exporting.runtime as runtime_module

        entry = runtime_module.FlavorSupportEntry(
            flavor_id=_EchoFlavor.flavor_id,
            artifact_role="model",
            loader=f"{_EchoFlavor.__module__}:{_EchoFlavor.__qualname__}",
            dependencies=("onnxruntime", "numpy"),
            signature_required=True,
            security_mode=SECURITY_MODE_SAFE,
            exportable=True,
            readable=True,
            batch_inference_capable=True,
            online_serveable=True,
        )
        monkeypatch.setattr(runtime_module, "SERVEABLE_FLAVOR_MATRIX", (entry,))
        runtime_module._validate_matrix_registry(_loader()._flavors)

    @pytest.mark.parametrize("supported_formats", ((), [], ("ONNX",)))
    def test_matrix_rejects_invalid_supported_formats(
        self,
        monkeypatch: pytest.MonkeyPatch,
        supported_formats: object,
    ) -> None:
        """Serveable flavors fail during composition, before artifact loading."""
        import tributo.exporting.runtime as runtime_module

        class _InvalidFormatsFlavor(_EchoFlavor):
            pass

        monkeypatch.setattr(
            _InvalidFormatsFlavor, "supported_formats", supported_formats
        )
        entry = runtime_module.FlavorSupportEntry(
            flavor_id=_InvalidFormatsFlavor.flavor_id,
            artifact_role="model",
            loader=(
                f"{_InvalidFormatsFlavor.__module__}:"
                f"{_InvalidFormatsFlavor.__qualname__}"
            ),
            dependencies=(),
            signature_required=True,
            security_mode=SECURITY_MODE_SAFE,
            exportable=True,
            readable=True,
            batch_inference_capable=True,
            online_serveable=True,
        )
        registry = FlavorRegistry()
        registry.register(_InvalidFormatsFlavor)
        monkeypatch.setattr(runtime_module, "SERVEABLE_FLAVOR_MATRIX", (entry,))

        with pytest.raises(JobConfigurationError, match="supported_formats"):
            runtime_module._validate_matrix_registry(registry)

    def test_signature_mismatch_fails_fast(self, tmp_path: Path) -> None:
        """manifest 签名与实际模型输入不一致 → ModelSchemaMismatchError。"""
        bundle = build_test_bundle(tmp_path)

        class _MismatchedModel(_EchoModel):
            input_names = ("other_input",)

        class _MismatchedFlavor(_EchoFlavor):
            def load(
                self,
                artifact: Any,
                *,
                role: str,
                unsafe: bool = False,
                architecture_id: str | None = None,
            ) -> BundleModel:
                return _MismatchedModel()

        with pytest.raises(ModelSchemaMismatchError, match="does not match"):
            _loader(_MismatchedFlavor).open(str(bundle), role="inference")

    def test_declared_rank_mismatch_rejected(self, tmp_path: Path) -> None:
        """manifest 声明 rank 1 (2,)，模型实际 rank 2 (2,3) → 拒绝。

        A naive zip-over-dims comparison would truncate and let this
        pass — the rank must be checked before comparing dimensions.
        """
        bundle = build_test_bundle(tmp_path, input_field_shape=(2,))

        class _RankMismatchModel(_EchoModel):
            input_shapes: tuple[tuple[int | None, ...], ...] = ((2, 3),)

        class _RankMismatchFlavor(_EchoFlavor):
            def load(
                self,
                artifact: Any,
                *,
                role: str,
                unsafe: bool = False,
                architecture_id: str | None = None,
            ) -> BundleModel:
                return _RankMismatchModel()

        with pytest.raises(ModelSchemaMismatchError, match="declares rank"):
            _loader(_RankMismatchFlavor).open(str(bundle), role="inference")

    def test_declared_output_shape_mismatch_rejected(self, tmp_path: Path) -> None:
        """manifest 声明的输出固定维与实际不一致 → 拒绝。"""
        bundle = build_test_bundle(tmp_path, output_field_shapes={"label": (2,)})

        class _OutputMismatchModel(_EchoModel):
            output_shapes: tuple[tuple[int | None, ...], ...] = ((3,), (None, 2))

        class _OutputMismatchFlavor(_EchoFlavor):
            def load(
                self,
                artifact: Any,
                *,
                role: str,
                unsafe: bool = False,
                architecture_id: str | None = None,
            ) -> BundleModel:
                return _OutputMismatchModel()

        with pytest.raises(ModelSchemaMismatchError, match="output"):
            _loader(_OutputMismatchFlavor).open(str(bundle), role="inference")

    def test_declared_shapes_matching_pass(self, tmp_path: Path) -> None:
        """动态轴（"batch" ↔ None）与固定维一致 → 通过。"""
        bundle = build_test_bundle(tmp_path, input_field_shape=("batch", 2))
        runtime = _loader().open(str(bundle), role="inference")
        runtime.close()

    def test_incomplete_input_dtypes_rejected(self, tmp_path: Path) -> None:
        """模型元数据不完整（input_dtypes 为空）→ 拒绝而非 zip 静默放行。"""
        bundle = build_test_bundle(tmp_path)

        class _IncompleteModel(_EchoModel):
            input_dtypes: tuple[str, ...] = ()

        class _IncompleteFlavor(_EchoFlavor):
            def load(
                self,
                artifact: Any,
                *,
                role: str,
                unsafe: bool = False,
                architecture_id: str | None = None,
            ) -> BundleModel:
                return _IncompleteModel()

        with pytest.raises(ModelSchemaMismatchError, match="incomplete model"):
            _loader(_IncompleteFlavor).open(str(bundle), role="inference")

    def test_incomplete_output_shapes_rejected(self, tmp_path: Path) -> None:
        """模型元数据不完整（output_shapes 为空）→ 拒绝。"""
        bundle = build_test_bundle(tmp_path)

        class _IncompleteModel(_EchoModel):
            output_shapes: tuple[tuple[int | None, ...], ...] = ()

        class _IncompleteFlavor(_EchoFlavor):
            def load(
                self,
                artifact: Any,
                *,
                role: str,
                unsafe: bool = False,
                architecture_id: str | None = None,
            ) -> BundleModel:
                return _IncompleteModel()

        with pytest.raises(ModelSchemaMismatchError, match="incomplete model"):
            _loader(_IncompleteFlavor).open(str(bundle), role="inference")


# ── Runtime lifecycle ──────────────────────────────────────────────────────────


class _RecordingReader(BundleReader):
    """Observe actual materialization contexts without replacing artifacts."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        super().__init__(cache_dir=cache_dir)
        self.exits: list[bool] = []

    @contextmanager
    def open_artifact(
        self,
        manifest_or_bundle_uri: BundleRef | str,
        *,
        role: str | None = None,
        artifact_name: str | None = None,
        storage_profile: str | None = None,
        manifest: ExportManifest | None = None,
        manifest_bytes: bytes | None = None,
    ) -> Iterator[ResolvedArtifact]:
        with super().open_artifact(
            manifest_or_bundle_uri,
            role=role,
            artifact_name=artifact_name,
            storage_profile=storage_profile,
            manifest=manifest,
            manifest_bytes=manifest_bytes,
        ) as artifact:
            index = len(self.exits)
            self.exits.append(False)
            try:
                yield artifact
            finally:
                self.exits[index] = True


class TestRuntimeLifecycle:
    """Runtime 持有 reader context；close 幂等；异常关闭不泄漏。"""

    def test_close_is_idempotent(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path)
        runtime = _loader().open(str(bundle), role="inference")
        runtime.close()
        runtime.close()  # 第二次 close 是 no-op

    def test_close_after_load_keeps_model_usable(self, tmp_path: Path) -> None:
        """加载完成后关闭资源，predict 仍工作（模型已入内存）。"""
        bundle = build_test_bundle(tmp_path)
        runtime = _loader().open(str(bundle), role="inference")
        runtime.close()
        result = runtime.predict(
            {"float_input": np.array([[5.0, 5.0]], dtype=np.float32)}
        )
        np.testing.assert_allclose(result["probabilities"], [[6.0, 6.0]])

    def test_failed_load_closes_artifact_context(self, tmp_path: Path) -> None:
        """flavor.load 抛错时 reader context 必须被正确关闭。"""
        bundle = build_test_bundle(tmp_path)

        class _ExplodingFlavor(_EchoFlavor):
            def load(
                self,
                artifact: Any,
                *,
                role: str,
                unsafe: bool = False,
                architecture_id: str | None = None,
            ) -> BundleModel:
                raise RuntimeError("boom")

        reader = _RecordingReader()
        registry = FlavorRegistry()
        registry.register(_ExplodingFlavor)
        loader = BundleModelLoader(bundle_reader=reader, flavor_registry=registry)
        with pytest.raises(RuntimeError, match="boom"):
            loader.open(str(bundle), role="inference")
        assert reader.exits and reader.exits[-1] is True, (
            "artifact context was not closed"
        )

    def test_manifest_view_available(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(tmp_path)
        runtime = _loader().open(str(bundle), role="inference")
        try:
            assert runtime.manifest.bundle_id == "bundle-e3-test"
            assert runtime.artifact.name == "model"
            assert runtime.resolved_artifact.entrypoint_path.name == "model.onnx"
        finally:
            runtime.close()


# ── End-to-end ONNX Runtime path ───────────────────────────────────────────────


class TestOnnxRuntimeEndToEnd:
    """真实 ONNX 模型经 BundleModelLoader 加载并推理。"""

    def test_load_and_predict_real_onnx(self, tmp_path: Path) -> None:
        bundle = build_test_bundle(
            tmp_path, onnx_path=_write_onnx_classifier_fixture(tmp_path)
        )
        loader = BundleModelLoader()
        inputs = {
            "float_input": np.array(
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32
            )
        }
        runtime = loader.open(str(bundle), role="inference")
        try:
            result = runtime.predict(inputs)
            np.testing.assert_array_equal(result["label"], [0, 0, 1])
            np.testing.assert_allclose(
                result["probabilities"],
                np.array(
                    [[0.5, 0.5], [0.7310586, 0.2689414], [0.2689414, 0.7310586]],
                    dtype=np.float32,
                ),
                rtol=1e-6,
                atol=1e-6,
            )
            assert result["label"].dtype == np.int64
            assert result["probabilities"].dtype == np.float32
            runtime.close()
            runtime.close()
            assert runtime.closed
            repeated = runtime.predict(inputs)
            np.testing.assert_array_equal(repeated["label"], result["label"])
            np.testing.assert_allclose(
                repeated["probabilities"], result["probabilities"]
            )
        finally:
            runtime.close()

    @pytest.mark.parametrize("failure_kind", ("load", "signature"))
    def test_real_onnx_failure_closes_artifact_context(
        self, tmp_path: Path, failure_kind: str
    ) -> None:
        reader = _RecordingReader(cache_dir=tmp_path / "cache")
        expected_error: type[ModelLoadError] | type[ModelSchemaMismatchError]
        if failure_kind == "load":
            bundle = build_test_bundle(tmp_path, model_bytes=b"invalid-onnx-model")
            expected_error = ModelLoadError
            expected_message = "Failed to load ONNX"
        else:
            bundle = build_test_bundle(
                tmp_path,
                onnx_path=_write_onnx_classifier_fixture(tmp_path),
                input_field_name="unexpected_input",
            )
            expected_error = ModelSchemaMismatchError
            expected_message = "input"
        with pytest.raises(expected_error, match=expected_message):
            BundleModelLoader(bundle_reader=reader).open(str(bundle), role="inference")
        assert reader.exits == [True]

    def test_default_loader_requires_typed_signature(self, tmp_path: Path) -> None:
        """默认 loader（真实 ONNXRuntimeFlavor）拒绝空签名 bundle。"""
        bundle = build_test_bundle(tmp_path, with_signature=False)
        loader = BundleModelLoader()
        with pytest.raises(UnsupportedArtifactFormat, match="no typed"):
            loader.open(str(bundle), role="inference")


class TestFileUriAndE2E:
    """file:// URI 与真实 ONNX 路径的补充契约。"""

    def test_file_uri_scheme_accepted(self, tmp_path: Path) -> None:
        """file:// 前缀的 bundle URI 应可用（与 BundleOutputConfig 一致）。"""
        bundle = build_test_bundle(tmp_path)
        runtime = _loader().open("file://" + str(bundle), role="inference")
        try:
            assert runtime.manifest.bundle_id == "bundle-e3-test"
        finally:
            runtime.close()

    def test_file_uri_real_onnx_predict(self, tmp_path: Path) -> None:
        """file:// URI + 真实 ONNX 模型端到端推理。"""
        bundle = build_test_bundle(
            tmp_path, onnx_path=_write_onnx_classifier_fixture(tmp_path)
        )
        loader = BundleModelLoader()
        with loader.open("file://" + str(bundle), role="inference") as runtime:
            result = runtime.predict(
                {"float_input": np.array([[0.5, 0.5]], dtype=np.float32)}
            )
            assert result["label"].shape == (1,)
            assert result["probabilities"].shape == (1, 2)


def test_runtime_public_contract_stability_scope() -> None:

    for obj in (
        BundleReaderLike,
        BundleModel,
        BundleModelFlavor,
        FlavorSupportEntry,
        BundleModelLoader,
        BundleModelRuntime,
        ONNXRuntimeFlavor,
        FlavorRegistry,
        ArtifactCapability,
        CapabilityRegistry,
        get_default_capability_registry,
        PluginLoadDiagnostic,
        UnsupportedArtifactFormat,
    ):
        assert get_stability(obj) == "stable"
    for beta_obj in (ExportRegistry, ModelFactoryRegistry, DependencySpec):
        assert get_stability(beta_obj) == "beta"
