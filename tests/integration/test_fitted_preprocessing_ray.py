"""Ray Jobs checks for fitting and replaying portable preprocessing state."""

import numpy as np
import pandas as pd
import pytest
import ray

from tributo.training.features.fitted import (
    CategoricalFeature,
    FittedPreprocessing,
    NumericFeature,
    PreprocessingSpec,
    apply_preprocessing,
    fit_and_apply_roles,
)


@pytest.fixture
def ray_cluster():
    already_initialized = ray.is_initialized()
    if not already_initialized:
        ray.init(address="auto")
    try:
        yield
    finally:
        if not already_initialized:
            ray.shutdown()


@pytest.mark.integration
@pytest.mark.slow
def test_fitted_state_reuses_training_statistics_for_new_data(ray_cluster) -> None:
    train = ray.data.from_items(
        [
            {"city": "a", "amount": 1.0},
            {"city": "b", "amount": 3.0},
            {"city": "a", "amount": 5.0},
            {"city": "b", "amount": 7.0},
        ],
        override_num_blocks=2,
    )
    spec = PreprocessingSpec(
        features=(
            CategoricalFeature(
                name="city", impute="mode", encoding="one_hot", unknown="ignore"
            ),
            NumericFeature(name="amount", impute="mean", scale="standard"),
        )
    )
    validation = ray.data.from_items(
        [{"city": "unknown", "amount": None}, {"city": None, "amount": 1000.0}],
        override_num_blocks=2,
    )
    fitted, roles = fit_and_apply_roles(
        {"train": train, "validation": validation}, spec
    )
    loaded = FittedPreprocessing.model_validate_json(fitted.canonical_bytes())
    batch = pd.DataFrame({"city": ["unknown", None], "amount": [None, 1000.0]})
    actual = loaded.transform_batch(batch)
    assert actual.columns.tolist() == ["city__onehot_0", "city__onehot_1", "amount"]
    np.testing.assert_array_equal(actual.iloc[0, :2], [0, 0])
    np.testing.assert_array_equal(actual.iloc[1, :2], [1, 0])
    assert actual.iloc[0]["amount"] == pytest.approx(0.0)
    assert actual.iloc[1]["amount"] == pytest.approx((1000 - 4) / np.sqrt(5))
    validation_rows = roles["validation"].take_all()
    expected = actual.sort_values("amount").to_numpy()
    assert pd.DataFrame(validation_rows).sort_values(
        "amount"
    ).to_numpy() == pytest.approx(expected)
    replay = ray.data.from_items(
        [
            {"city": "unknown", "amount": None},
            {"city": None, "amount": 1000.0},
        ],
        override_num_blocks=2,
    )
    rows = apply_preprocessing(replay, loaded).take_all()
    assert pd.DataFrame(rows).sort_values("amount").to_numpy() == pytest.approx(
        expected
    )
