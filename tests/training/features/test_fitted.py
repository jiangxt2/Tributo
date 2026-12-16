"""Legacy fitted states retain a verifiable prepared feature binding."""

import pandas as pd
import pytest
from pydantic import ValidationError

from tributo.algorithms.api import InputBinding
from tributo.training.features.fitted import (
    CategoricalState,
    FittedPreprocessing,
    NumericState,
    model_input_binding,
)


def test_legacy_metadata_round_trips_without_executing_transforms() -> None:
    state = FittedPreprocessing(
        features=(
            CategoricalState(
                name="city",
                categories=("a", "b"),
                fill_value="a",
                encoding="one_hot",
                unknown="ignore",
            ),
            NumericState(name="amount", fill_value=2),
        )
    )
    restored = FittedPreprocessing.model_validate_json(state.canonical_bytes())
    assert restored.digest == state.digest
    assert restored.output_columns == ("city__onehot_0", "city__onehot_1", "amount")
    with pytest.raises(ValueError, match="requires prepared inputs"):
        restored.transform_batch(pd.DataFrame({"city": ["a"], "amount": [4]}))


def test_legacy_metadata_rejects_colliding_output_columns() -> None:
    with pytest.raises(ValidationError, match="feature names must each be unique"):
        FittedPreprocessing(
            features=(
                CategoricalState(
                    name="city",
                    categories=("a",),
                    fill_value="a",
                    encoding="one_hot",
                    unknown="ignore",
                ),
                NumericState(name="city__onehot_0", fill_value=0),
            )
        )


def test_model_binding_derives_expanded_features_without_changing_raw_plan() -> None:
    state = FittedPreprocessing(
        features=(
            CategoricalState(
                name="city",
                categories=("a", "b"),
                fill_value="a",
                encoding="one_hot",
                unknown="ignore",
            ),
            NumericState(name="amount", fill_value=2),
        )
    )
    raw = InputBinding(
        name="train",
        resolver_id="test.input",
        reference="test.rows",
        feature_names=("city", "amount"),
        label_name="label",
    )
    model = model_input_binding(raw, state)
    assert raw.feature_names == ("city", "amount")
    assert model.feature_names == ("city__onehot_0", "city__onehot_1", "amount")
    assert model.label_name == "label"
    with pytest.raises(ValueError, match="feature order"):
        model_input_binding(
            InputBinding(
                name="train",
                resolver_id="test.input",
                reference="test.rows",
                feature_names=("amount", "city"),
            ),
            state,
        )
