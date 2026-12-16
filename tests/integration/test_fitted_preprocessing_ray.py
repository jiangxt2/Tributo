"""External Ray Jobs coverage for native preprocessing fit boundaries."""

import pytest
import ray

from tributo.training.features.ray_execution import prepare_ray_roles
from tributo.training.features.ray_preprocessing import RayPreprocessingSpec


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
def test_fold_fits_only_on_training_rows_and_keeps_label_out_of_inference(ray_cluster):
    train = ray.data.from_items(
        [
            {"x": 0.0, "city": "a", "label": "no"},
            {"x": 2.0, "city": "b", "label": "yes"},
        ]
    )
    heldout = ray.data.from_items([{"x": 10.0, "city": "unseen", "label": "yes"}])
    spec = RayPreprocessingSpec.model_validate(
        {
            "steps": [
                {"name": "MinMaxScaler", "args": [["x"]]},
                {"name": "OneHotEncoder", "args": [["city"]]},
            ],
            "label_steps": [{"name": "LabelEncoder", "args": ["label"]}],
        }
    )
    roles, state = prepare_ray_roles(
        {"train": train, "heldout": heldout},
        spec,
        raw_columns=("x", "city"),
        label="label",
        invocation={},
    )
    assert state.output_columns == ("x", "city__0", "city__1")
    row = roles["heldout"].take(1)[0]
    assert row["x"] == pytest.approx(5.0)
    assert (row["city__0"], row["city__1"]) == (0, 0)
    assert row["label"] == 1
    assert state.raw_columns == ("x", "city")
