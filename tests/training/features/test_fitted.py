"""Behavior of the portable fitted preprocessing contract."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from pydantic import ValidationError

from tributo.algorithms.api import InputBinding
from tributo.training.features.fitted import (
    CategoricalFeature,
    CategoricalState,
    FittedPreprocessing,
    NumericFeature,
    NumericState,
    PreprocessingSpec,
    _categorical_batch,
    _fill_categorical,
    fit_and_apply_roles,
    model_input_binding,
)


def _state(unknown: str = "ignore") -> FittedPreprocessing:
    return FittedPreprocessing(
        features=(
            CategoricalState(
                name="city",
                fill_value="a",
                categories=("a", "b"),
                encoding="one_hot",
                unknown=unknown,
            ),
            NumericState(name="amount", fill_value=4, mean=4, scale=2),
        )
    )


def test_state_round_trip_preserves_mapping_and_transformation() -> None:
    state = _state()
    loaded = FittedPreprocessing.model_validate_json(state.canonical_bytes())
    batch = pd.DataFrame(
        {"city": ["b", None, "unknown"], "amount": [6.0, None, 2.0], "id": [3, 2, 1]}
    )
    result = loaded.transform_batch(batch)
    assert loaded.digest == state.digest
    assert result.columns.tolist() == [
        "city__onehot_0",
        "city__onehot_1",
        "amount",
        "id",
    ]
    np.testing.assert_array_equal(result["city__onehot_0"], [0, 1, 0])
    np.testing.assert_array_equal(result["city__onehot_1"], [1, 0, 0])
    np.testing.assert_array_equal(result["amount"], [1, 0, -1])
    assert result["id"].tolist() == [3, 2, 1]
    assert result["amount"].dtype == np.dtype("float32")


def test_unknown_category_is_rejected_when_requested() -> None:
    with pytest.raises(ValueError, match="unknown category"):
        _state("error").transform_batch(
            pd.DataFrame({"city": ["other"], "amount": [1]})
        )


@pytest.mark.parametrize(
    ("encoding", "expected"),
    [("one_hot", [[1.0, 0.0], [0.0, 1.0]]), ("ordinal", [[0], [1]])],
)
def test_dictionary_encoded_strings_preserve_fill_and_type_checks(
    encoding: str, expected: list[list[float]]
) -> None:
    batch = pa.table(
        {"city": pa.array(["a", None], type=pa.dictionary(pa.int8(), pa.string()))}
    ).to_pandas()
    assert isinstance(batch["city"].dtype, pd.CategoricalDtype)
    cleaned = _categorical_batch(batch, name="city")
    assert cleaned["city"].tolist() == ["a", None]
    assert _fill_categorical(batch, name="city", fill="missing")["city"].tolist() == [
        "a",
        "missing",
    ]
    state = FittedPreprocessing(
        features=(
            CategoricalState(
                name="city",
                fill_value="missing",
                categories=("a", "missing"),
                encoding=encoding,
                unknown="error",
            ),
        )
    )
    np.testing.assert_array_equal(state.transform_batch(batch).to_numpy(), expected)
    invalid = pd.DataFrame({"city": pd.Categorical([7, None])})
    with pytest.raises(ValueError, match="must contain strings"):
        _categorical_batch(invalid, name="city")
    with pytest.raises(ValueError, match="must contain strings"):
        state.transform_batch(invalid)


def test_invalid_states_and_colliding_columns_are_rejected() -> None:
    with pytest.raises(ValidationError, match="categories must be unique"):
        CategoricalState(
            name="city",
            fill_value="a",
            categories=("a", "a"),
            encoding="ordinal",
            unknown="error",
        )
    with pytest.raises(ValidationError, match="feature names must be unique"):
        PreprocessingSpec(
            features=(
                NumericFeature(name="x", impute="mean"),
                CategoricalFeature(
                    name="x", impute="mode", encoding="ordinal", unknown="error"
                ),
            )
        )
    with pytest.raises(ValueError, match="collide"):
        _state().transform_batch(
            pd.DataFrame({"city": ["a"], "amount": [1], "city__onehot_0": [7]})
        )


def test_invalid_and_non_finite_feature_values_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        _state().transform_batch(
            pd.DataFrame({"city": ["a"], "amount": [float("inf")]})
        )
    with pytest.raises(ValueError, match="must contain strings"):
        _state().transform_batch(pd.DataFrame({"city": [12], "amount": [1]}))
    with pytest.raises(ValueError, match="overflows float32"):
        _state().transform_batch(pd.DataFrame({"city": ["a"], "amount": [1e100]}))
    with pytest.raises(ValueError, match="missing input features"):
        _state().transform_batch(pd.DataFrame({"city": ["a"]}))


def test_ordinal_unknown_category_has_explicit_sentinel() -> None:
    state = FittedPreprocessing(
        features=(
            CategoricalState(
                name="city",
                fill_value="a",
                categories=("a", "b"),
                encoding="ordinal",
                unknown="ignore",
            ),
        )
    )
    assert state.transform_batch(pd.DataFrame({"city": ["b", "unknown"]}))[
        "city"
    ].tolist() == [1, -1]


def test_fitting_requires_explicit_training_role() -> None:
    spec = PreprocessingSpec(features=(NumericFeature(name="x", impute="mean"),))
    with pytest.raises(ValueError, match="explicit train role"):
        fit_and_apply_roles({"validation": object()}, spec)


def test_model_binding_derives_expanded_features_without_changing_raw_plan() -> None:
    raw = InputBinding(
        name="train",
        resolver_id="test.input",
        reference="test.rows",
        feature_names=("city", "amount"),
        label_name="label",
    )
    model = model_input_binding(raw, _state())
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
            _state(),
        )
