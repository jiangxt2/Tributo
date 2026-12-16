import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from ray.data import Preprocessor
from ray.data.preprocessors import (
    Chain,
    Concatenator,
    MinMaxScaler,
    SimpleImputer,
    Tokenizer,
    TorchVisionPreprocessor,
)

from tributo.inference.preprocessing import BundlePreprocessing
from tributo.training.features.ray_execution import (
    _transform_training_batch,
    prepare_ray_roles,
    transform_ray_frame,
)
from tributo.training.features.ray_preprocessing import (
    RayFeatureColumn,
    RayFittedPreprocessing,
    RayPreprocessingSpec,
    RayPreprocessorState,
    build_ray_preprocessor,
    resolve_ray_preprocessor,
)


def test_json_chain_passes_ray_constructor_arguments() -> None:
    spec = RayPreprocessingSpec.model_validate(
        {
            "steps": [
                {
                    "name": "Chain",
                    "steps": [
                        {
                            "name": "SimpleImputer",
                            "args": [["amount"]],
                            "kwargs": {"strategy": "constant", "fill_value": 7},
                        },
                        {
                            "name": "MinMaxScaler",
                            "kwargs": {
                                "columns": ["amount"],
                                "output_columns": ["scaled"],
                            },
                        },
                    ],
                }
            ]
        }
    )

    chain = build_ray_preprocessor(spec.steps)

    assert isinstance(chain, Chain)
    imputer, scaler = chain.preprocessors
    assert isinstance(imputer, SimpleImputer)
    assert imputer.fill_value == 7
    assert isinstance(scaler, MinMaxScaler)
    assert scaler.output_columns == ["scaled"]


def test_only_public_ray_names_resolve() -> None:
    with pytest.raises(ValueError, match="not a public Ray Data preprocessor"):
        resolve_ray_preprocessor("ray.data.preprocessors.StandardScaler")


def test_constructor_errors_remain_ray_errors() -> None:
    spec = RayPreprocessingSpec.model_validate(
        {"steps": [{"name": "StandardScaler", "kwargs": {"unknown_option": True}}]}
    )
    with pytest.raises(TypeError, match="unknown_option"):
        build_ray_preprocessor(spec.steps)


def test_duplicate_output_bindings_fail_before_fitting() -> None:
    with pytest.raises(ValidationError, match="output columns must be"):
        RayPreprocessingSpec.model_validate(
            {
                "steps": [{"name": "StandardScaler", "args": [["amount"]]}],
                "output_columns": ["amount", "amount"],
            }
        )


def test_untrusted_state_is_rejected_before_payload_decode() -> None:
    state = RayPreprocessorState(
        ray_version="2.59.0", payload_b64="not base64", payload_type="bytes"
    )
    with pytest.raises(ValueError, match="requires unsafe=True"):
        state.restore()


def test_native_sdk_callable_survives_serialization() -> None:
    def split_commas(value: str) -> list[str]:
        return value.split(",")

    state = RayPreprocessorState.capture(
        Tokenizer(["text"], tokenization_fn=split_commas)
    )
    recovered = RayPreprocessorState.model_validate_json(state.model_dump_json())

    batch = recovered.restore(unsafe=True).transform_batch(
        pd.DataFrame({"text": ["one,two words"]})
    )

    assert recovered.digest == state.digest
    assert batch["text"].iloc[0] == ["one", "two words"]


class _ReverseRows(Preprocessor):
    _is_fittable = False

    def __init__(self, reset_index: bool) -> None:
        super().__init__()
        self.reset_index = reset_index

    def _transform_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        reversed_df = df.iloc[::-1]
        return reversed_df.reset_index(drop=True) if self.reset_index else reversed_df


@pytest.mark.parametrize("target", ["feature", "label"])
@pytest.mark.parametrize("reset_index", [False, True])
def test_sdk_preprocessor_cannot_swap_rows_before_binding(target, reset_index) -> None:
    state = RayPreprocessorState.capture(_ReverseRows(reset_index))
    processor = state.restore(unsafe=True)
    batch = pd.DataFrame({"x": [10, 20], "label": [0, 1], "id": ["a", "b"]})
    with pytest.raises(ValueError, match="preserve row identity and order"):
        _transform_training_batch(
            batch,
            features=processor if target == "feature" else None,
            labels=processor if target == "label" else None,
            raw_columns=("x",),
            output_columns=("x",),
            label="label",
            label_output=None,
        )


@pytest.mark.parametrize(
    ("concatenate", "index"),
    [
        pytest.param(False, [0, 1], id="single-step"),
        pytest.param(True, [0, 1], id="concatenator"),
        pytest.param(True, [1, 0], id="reversed-index"),
        pytest.param(True, [9, 4], id="nonconsecutive-index"),
    ],
)
def test_sdk_pandas_preprocessor_preserves_label_and_id_alignment(
    concatenate: bool, index: list[int]
) -> None:
    class DoubleFeature(Preprocessor):
        _is_fittable = False

        def _transform_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
            return df.assign(x=df["x"] * 2)

    processor: Preprocessor = DoubleFeature()
    output = "x"
    if concatenate:
        output = "vector"
        processor = Chain(processor, Concatenator(["x"], output_column_name=output))

    result = _transform_training_batch(
        pd.DataFrame({"x": [10, 20], "label": [0, 1], "id": ["a", "b"]}, index=index),
        features=processor,
        labels=None,
        raw_columns=("x",),
        output_columns=(output,),
        label="label",
        label_output=None,
    )
    assert result.index.tolist() == index
    assert result["label"].tolist() == [0, 1]
    assert result["id"].tolist() == ["a", "b"]
    if concatenate:
        np.testing.assert_array_equal(np.stack(result[output]), [[20], [40]])
    else:
        assert result[output].tolist() == [20, 40]


def test_row_wise_torchvision_preserves_label_and_id_alignment() -> None:
    pipeline = Chain(
        TorchVisionPreprocessor(
            ["image"], transform=lambda value: value * 2, output_columns=["vector"]
        )
    )
    state = RayFittedPreprocessing(
        raw_columns=("image",),
        columns=(RayFeatureColumn(name="vector", width=2),),
        state=RayPreprocessorState.capture(pipeline),
    )
    images = np.array([[1, 2], [3, 4]], dtype=np.float32)
    batch = pd.DataFrame(
        {"image": list(images), "label": [0, 1], "id": ["a", "b"]}, index=[9, 4]
    )
    result = _transform_training_batch(
        batch,
        features=state.load(unsafe=True),
        labels=None,
        raw_columns=state.raw_columns,
        output_columns=("vector",),
        label="label",
        label_output=None,
    )

    prepared = state.bind_batch(result)
    assert prepared.index.tolist() == [9, 4]
    assert prepared.to_dict(orient="records") == [
        {"label": 0, "id": "a", "vector__0": 2.0, "vector__1": 4.0},
        {"label": 1, "id": "b", "vector__0": 6.0, "vector__1": 8.0},
    ]
    preprocessor = BundlePreprocessing(state, state.digest, unsafe=True)
    for inputs in (images, images.tolist()):
        replay = preprocessor.transform({"image": inputs})
        for name in state.output_columns:
            np.testing.assert_array_equal(replay[name], prepared[name])


def test_batched_torchvision_still_requires_verifiable_row_order() -> None:
    processor = TorchVisionPreprocessor(
        ["image"], transform=lambda value: value, batched=True
    )
    with pytest.raises(
        ValueError, match="batched TorchVision transforms cannot verify row order"
    ):
        transform_ray_frame(processor, pd.DataFrame({"image": [np.array([1, 2])]}))


@pytest.mark.parametrize("non_feature", ["outcome", "treatment", "identity"])
def test_label_only_preprocessing_rejects_non_feature_columns(non_feature) -> None:
    spec = RayPreprocessingSpec.model_validate(
        {
            "label_steps": [{"name": "LabelEncoder", "args": ["outcome"]}],
            "output_columns": ["x", non_feature],
        }
    )
    with pytest.raises(ValueError, match="only select raw feature columns"):
        prepare_ray_roles(
            {"train": object()},
            spec,
            raw_columns=("x",),
            label="outcome",
            invocation={},
        )
