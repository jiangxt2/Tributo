"""Legacy transformer metadata remains readable without executable transforms."""

import numpy as np
import pytest

from tributo.training.features.transformer import FeatureTransformer


def test_legacy_feature_artifact_remains_readable(tmp_path) -> None:
    transformer = FeatureTransformer.from_state(
        {
            "features": [
                {"name": "category", "type": "sparse", "vocab_size": 10},
                {"name": "value", "type": "dense", "norm": "minmax"},
            ],
            "label_encoders": {"category": {"1": 0, "2": 1}},
            "norm_params": {"value": {"min": 1.0, "max": 3.0}},
        }
    )
    path = tmp_path / "legacy.json"
    transformer.save(path)
    restored = FeatureTransformer.load(path)
    assert restored.features == transformer.features
    assert restored.to_state() == transformer.to_state()
    with pytest.raises(ValueError, match="requires prepared inputs"):
        restored.transform({"category": np.array([1]), "value": np.array([2.0])})


def test_legacy_fitting_requires_native_configuration() -> None:
    with pytest.raises(ValueError, match="configure Ray Data preprocessing"):
        FeatureTransformer([]).fit({})
