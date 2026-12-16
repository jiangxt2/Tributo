"""Portable, bounded state for fitted tabular feature preprocessing."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tributo.util.annotations import PublicAPI


class _Contract(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )


@PublicAPI(stability="alpha")
class NumericFeature(_Contract):
    """Numeric feature with explicit imputation and scaling rules."""

    kind: Literal["numeric"] = "numeric"
    name: str = Field(min_length=1)
    impute: Literal["mean", "constant"]
    fill_value: float | None = None
    scale: Literal["none", "standard"] = "none"

    @model_validator(mode="after")
    def _validate_fill(self) -> NumericFeature:
        if (self.impute == "constant") != (self.fill_value is not None):
            raise ValueError("constant imputation requires exactly one fill_value")
        return self


@PublicAPI(stability="alpha")
class CategoricalFeature(_Contract):
    """String feature with explicit imputation, encoding and unknown handling."""

    kind: Literal["categorical"] = "categorical"
    name: str = Field(min_length=1)
    impute: Literal["mode", "constant"]
    fill_value: str | None = None
    encoding: Literal["ordinal", "one_hot"]
    unknown: Literal["error", "ignore"]

    @model_validator(mode="after")
    def _validate_fill(self) -> CategoricalFeature:
        if (self.impute == "constant") != (self.fill_value is not None):
            raise ValueError("constant imputation requires exactly one fill_value")
        return self


Feature = Annotated[NumericFeature | CategoricalFeature, Field(discriminator="kind")]


@PublicAPI(stability="alpha")
class PreprocessingSpec(_Contract):
    """Ordered operations and limits for one training dataset."""

    features: tuple[Feature, ...] = Field(min_length=1)
    model_input_order: Literal["fitted"] | None = None
    max_categories: int = Field(default=10000, ge=1)
    max_state_bytes: int = Field(default=1_000_000, ge=1)

    @model_validator(mode="after")
    def _unique_features(self) -> PreprocessingSpec:
        names = [feature.name for feature in self.features]
        if len(names) != len(set(names)):
            raise ValueError("feature names must be unique")
        return self


class NumericState(_Contract):
    kind: Literal["numeric"] = "numeric"
    name: str = Field(min_length=1)
    fill_value: float
    mean: float = 0.0
    scale: float = Field(default=1.0, gt=0)


class CategoricalState(_Contract):
    kind: Literal["categorical"] = "categorical"
    name: str = Field(min_length=1)
    fill_value: str
    categories: tuple[str, ...] = Field(min_length=1)
    encoding: Literal["ordinal", "one_hot"]
    unknown: Literal["error", "ignore"]

    @model_validator(mode="after")
    def _unique_categories(self) -> CategoricalState:
        if len(self.categories) != len(set(self.categories)):
            raise ValueError("categories must be unique")
        return self


FeatureState = Annotated[NumericState | CategoricalState, Field(discriminator="kind")]


@PublicAPI(stability="alpha")
class FittedPreprocessing(_Contract):
    """Frozen operations and model-feature order, containing no executable code."""

    schema_version: Literal[1] = 1
    features: tuple[FeatureState, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_names(self) -> FittedPreprocessing:
        raw = [feature.name for feature in self.features]
        output = self.output_columns
        if len(raw) != len(set(raw)) or len(output) != len(set(output)):
            raise ValueError("raw and output feature names must each be unique")
        return self

    @property
    def output_columns(self) -> tuple[str, ...]:
        result: list[str] = []
        for feature in self.features:
            if isinstance(feature, CategoricalState) and feature.encoding == "one_hot":
                result.extend(
                    f"{feature.name}__onehot_{i}"
                    for i in range(len(feature.categories))
                )
            else:
                result.append(feature.name)
        return tuple(result)

    def canonical_bytes(self) -> bytes:
        """Return deterministic JSON for identity and bundle publication."""
        return json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def transform_batch(self, batch: pd.DataFrame) -> pd.DataFrame:
        """Callers of legacy artifacts must supply the original prepared input."""
        raise ValueError(
            "legacy preprocessing requires prepared inputs or retraining with Ray Data"
        )


@PublicAPI(stability="alpha")
def fit_preprocessing(dataset: Any, spec: PreprocessingSpec) -> FittedPreprocessing:
    """Retired entry point for the legacy feature-processing format."""
    raise ValueError(
        "legacy preprocessing is retired; configure Ray Data preprocessing"
    )


@PublicAPI(stability="alpha")
def apply_preprocessing(dataset: Any, state: FittedPreprocessing) -> Any:
    """A legacy state can verify prepared inputs but cannot execute transforms."""
    raise ValueError(
        "legacy preprocessing requires prepared inputs or retraining with Ray Data"
    )


@PublicAPI(stability="alpha")
def fit_and_apply_roles(
    datasets: Mapping[str, Any], spec: PreprocessingSpec
) -> tuple[FittedPreprocessing, dict[str, Any]]:
    """Retired entry point for the legacy feature-processing format."""
    raise ValueError(
        "legacy preprocessing is retired; configure Ray Data preprocessing"
    )


def model_input_binding(binding: Any, state: FittedPreprocessing) -> Any:
    """Derive model-facing columns without mutating the planned raw binding."""
    from tributo.algorithms.api import InputBinding

    if not isinstance(binding, InputBinding):
        raise TypeError("binding must be an InputBinding")
    raw_columns = tuple(feature.name for feature in state.features)
    if binding.feature_names != raw_columns:
        raise ValueError("raw input binding differs from preprocessing feature order")
    return replace(binding, feature_names=state.output_columns)


__all__ = [
    "CategoricalFeature",
    "FittedPreprocessing",
    "NumericFeature",
    "PreprocessingSpec",
    "apply_preprocessing",
    "fit_and_apply_roles",
    "fit_preprocessing",
]
