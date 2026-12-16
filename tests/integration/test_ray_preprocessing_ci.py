"""Check that Tributo composes Ray preprocessing and reuses fitted state."""

import pandas as pd
import pytest
import ray
from ray.data.preprocessors import Chain, MinMaxScaler, OrdinalEncoder, SimpleImputer

from tests.support.ray_preprocessing import (
    check_online_preprocessing,
    train_with_ray_preprocessing,
)
from tests.training.jobs.tune_objectives_gate_job import write_input
from tributo.inference.preprocessing import BundlePreprocessing
from tributo.training.features.ray_execution import prepare_ray_roles
from tributo.training.features.ray_preprocessing import (
    RayPreprocessingSpec,
    RayPreprocessorState,
    build_ray_preprocessor,
    fit_ray_preprocessing,
)


# Ray's shuffle aggregator holds a fractional CPU while map tasks need one CPU.
@pytest.mark.timeout(70)
@pytest.mark.parametrize("ray_local_runtime", [4], indirect=True, ids=["local_ray"])
def test_ray_preprocessing_reuses_training_fit_for_validation_and_batch(
    ray_local_runtime: None,
) -> None:
    train = ray.data.from_items(
        [
            {"amount": 0.0, "city": "a"},
            {"amount": 2.0, "city": "b"},
            {"amount": 8.0, "city": "a"},
            {"amount": 10.0, "city": "b"},
        ],
        override_num_blocks=2,
    )
    records = [{"amount": 50.0, "city": "a"}, {"amount": None, "city": "unseen"}]
    validation = ray.data.from_items(records)
    spec = RayPreprocessingSpec.model_validate(
        {
            "steps": [
                {
                    "name": "SimpleImputer",
                    "kwargs": {
                        "columns": ["amount"],
                        "strategy": "constant",
                        "fill_value": 4.0,
                    },
                },
                {
                    "name": "MinMaxScaler",
                    "kwargs": {
                        "columns": ["amount"],
                        "output_columns": ["scaled"],
                    },
                },
                {
                    "name": "OrdinalEncoder",
                    "kwargs": {"columns": ["city"], "output_columns": ["city_id"]},
                },
            ]
        }
    )
    preprocessor = build_ray_preprocessor(spec.steps)
    fitted = fit_ray_preprocessing(
        {"train": train, "validation": validation}, preprocessor
    )
    reference = Chain(
        SimpleImputer(["amount"], strategy="constant", fill_value=4.0),
        MinMaxScaler(["amount"], output_columns=["scaled"]),
        OrdinalEncoder(["city"], output_columns=["city_id"]),
    ).fit(train)

    actual_validation = fitted["validation"].to_pandas()
    state = RayPreprocessorState.capture(preprocessor)
    restored = RayPreprocessorState.model_validate_json(state.model_dump_json())
    raw_batch = pd.DataFrame(records)
    actual_batch = restored.restore(unsafe=True).transform_batch(raw_batch.copy())
    pd.testing.assert_frame_equal(
        actual_validation, reference.transform(validation).to_pandas()
    )
    pd.testing.assert_frame_equal(actual_batch, reference.transform_batch(raw_batch))
    assert actual_validation["scaled"].tolist() == pytest.approx([5.0, 0.4])
    assert actual_validation["city_id"].notna().tolist() == [True, False]
    assert sorted(fitted["train"].to_pandas()["scaled"]) == pytest.approx(
        [0.0, 0.2, 0.8, 1.0]
    )


@pytest.mark.timeout(110)
@pytest.mark.parametrize("ray_local_runtime", [4], indirect=True, ids=["local_ray"])
@pytest.mark.parametrize("algorithm", ["kmeans", "xgboost"])
def test_ray_preprocessing_reaches_model_artifacts(
    ray_local_runtime: None, algorithm: str, tmp_path
) -> None:
    input_path = write_input(tmp_path)
    bundle, fitted = train_with_ray_preprocessing(
        algorithm,
        tmp_path,
        input_path,
        worker_count=2 if algorithm == "kmeans" else 1,
    )
    check_online_preprocessing(bundle, fitted)


@pytest.mark.timeout(110)
@pytest.mark.parametrize("ray_local_runtime", [4], indirect=True, ids=["local_ray"])
def test_iterative_resume_replays_the_checkpoint_preprocessing(
    ray_local_runtime: None, tmp_path
) -> None:
    input_path = write_input(tmp_path)
    checkpoint = tmp_path / "checkpoint"
    _, fitted = train_with_ray_preprocessing(
        "linear_regression",
        tmp_path,
        input_path,
        worker_count=2,
        checkpoint_dir=checkpoint,
    )
    _, resumed = train_with_ray_preprocessing(
        "linear_regression",
        tmp_path,
        input_path,
        worker_count=2,
        resume_from=checkpoint,
    )
    assert fitted.digest == resumed.digest


@pytest.mark.parametrize("ray_local_runtime", [4], indirect=True, ids=["local_ray"])
def test_label_only_pipeline_replays_the_bound_raw_features(
    ray_local_runtime: None,
) -> None:
    spec = RayPreprocessingSpec.model_validate(
        {
            "label_steps": [{"name": "LabelEncoder", "args": ["outcome"]}],
            "output_columns": ["x"],
        }
    )
    train = ray.data.from_items(
        [{"x": 1.0, "outcome": "no"}, {"x": 2.0, "outcome": "yes"}]
    )
    roles, state = prepare_ray_roles(
        {"train": train}, spec, raw_columns=("x",), label="outcome", invocation={}
    )
    assert roles["train"].take_all() == [
        {"x": 1.0, "outcome": 0},
        {"x": 2.0, "outcome": 1},
    ]
    assert BundlePreprocessing(state, state.digest).transform({"x": [1.0]})[
        "x"
    ].tolist() == [1.0]
