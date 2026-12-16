import pandas as pd
import pytest
from pydantic import ValidationError
from ray.data.preprocessors import Chain, MinMaxScaler, SimpleImputer, Tokenizer

from tributo.training.features.ray_preprocessing import (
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
