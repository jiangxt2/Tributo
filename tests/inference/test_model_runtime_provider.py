"""Tests for the format-neutral model-runtime boundary."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tests.serving.bundle_fixtures import build_test_bundle
from tributo.exporting.executor import FITTED_PREPROCESSING_FILE
from tributo.exporting.models import BundleRef
from tributo.inference.contracts import ResolvedModelSelection
from tributo.integrations.model_runtimes.bundle import (
    BundleModelKernelProvider,
    BundlePredictionKernelFactory,
)
from tributo.training.features.fitted import FittedPreprocessing, NumericState


def _selection() -> ResolvedModelSelection:
    return ResolvedModelSelection(
        bundle_ref=BundleRef(
            canonical_uri="/models/bundle",
            bundle_id="bundle-1",
            manifest_sha256="a" * 64,
        ),
        role="inference",
        flavor_id="opaque-runtime-v1",
        storage_profile="model-domain",
        source_provenance="test",
    )


def test_bundle_kernel_factory_loads_only_when_worker_creates_kernel() -> None:
    runtime = object()
    factory = BundlePredictionKernelFactory(model=_selection())

    with patch(
        "tributo.integrations.model_runtimes.bundle.BundleModelLoader.open",
        return_value=runtime,
    ) as open_model:
        actual = factory.create()

    assert actual is runtime
    open_model.assert_called_once_with(
        "/models/bundle",
        role="inference",
        storage_profile="model-domain",
        unsafe=False,
        expected_manifest_sha256="a" * 64,
        use_case="batch",
    )


def test_bundle_model_provider_returns_serializable_factory() -> None:
    selection = _selection()

    factory = BundleModelKernelProvider().prediction_factory(selection)

    assert factory.model == selection
    assert factory.factory_id == "tributo.bundle-prediction-v1"


def test_bundle_model_provider_rejects_unresolved_models() -> None:
    with pytest.raises(TypeError, match="ResolvedModelSelection"):
        BundleModelKernelProvider().prediction_factory(object())


def test_bundle_kernel_loads_verified_fitted_state(tmp_path: Path) -> None:
    descriptor_path = (
        Path(__file__).parents[1] / "fixtures" / "bundle-runtime-classifier.json"
    )
    descriptor = json.loads(descriptor_path.read_text())
    model_bytes = base64.b64decode(descriptor["model_base64"], validate=True)
    assert hashlib.sha256(model_bytes).hexdigest() == descriptor["sha256"]
    state = FittedPreprocessing(
        features=(
            NumericState(name="x", fill_value=0),
            NumericState(name="y", fill_value=0),
        )
    )
    bundle = build_test_bundle(
        tmp_path,
        model_bytes=model_bytes,
        extra_files={FITTED_PREPROCESSING_FILE: ("aux", state.canonical_bytes())},
    )
    selection = _selection().model_copy(
        update={
            "bundle_ref": BundleRef(
                canonical_uri=str(bundle),
                bundle_id="bundle-e3-test",
                manifest_sha256=hashlib.sha256(
                    (bundle / "manifest.json").read_bytes()
                ).hexdigest(),
            ),
            "flavor_id": "onnx-runtime-v1",
            "storage_profile": None,
            "preprocessing_sha256": state.digest,
        }
    )
    kernel = BundlePredictionKernelFactory(model=selection).create()
    try:
        assert kernel.fitted_preprocessing.state == state
        assert kernel.fitted_preprocessing.digest == state.digest
        result = kernel.predict({"float_input": np.array([[1, 2]], dtype=np.float32)})
        assert result["label"].shape == (1,)
    finally:
        kernel.close()
