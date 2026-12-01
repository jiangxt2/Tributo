"""Compatibility loader for published CatBoost native Bundles."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tributo.exceptions import ModelLoadError
from tributo.exporting.capabilities import CapabilityRegistry
from tributo.integrations.flavors.catboost_legacy import CatBoostNativeFlavor


def test_legacy_flavor_is_available_without_an_exporter() -> None:
    capability = CapabilityRegistry.from_plugins(
        (), (CatBoostNativeFlavor,)
    ).for_flavor("catboost-native-v1")
    assert capability.readable and capability.batch and capability.serveable
    assert not capability.exportable
    assert capability.format_ids == ("catboost",)


def test_legacy_flavor_loads_metadata_and_predicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeCatBoost:
        def load_model(self, path: str) -> None:
            assert Path(path).name == "model.cbm"

        def predict(self, values: Any, *, prediction_type: str) -> Any:
            assert values.shape == (2, 2)
            return (
                ["no", "yes"]
                if prediction_type == "Class"
                else [[0.8, 0.2], [0.1, 0.9]]
            )

    module = ModuleType("catboost")
    module.CatBoost = FakeCatBoost
    monkeypatch.setitem(sys.modules, "catboost", module)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "feature_names": ["a", "b"],
                "cat_features": [],
                "classes": ["no", "yes"],
                "task": "classification",
                "class_count": 2,
            }
        )
    )
    artifact = SimpleNamespace(
        entrypoint_path=tmp_path / "model.cbm", path_for=lambda name: tmp_path / name
    )
    model = CatBoostNativeFlavor().load(artifact, role="inference")
    prediction = model.predict({"float_input": np.ones((2, 2), dtype=np.float32)})
    np.testing.assert_array_equal(prediction["label"], [0, 1])
    np.testing.assert_allclose(prediction["probabilities"], [[0.8, 0.2], [0.1, 0.9]])
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ModelLoadError, match="could not be loaded"):
        CatBoostNativeFlavor().load(artifact, role="inference")
