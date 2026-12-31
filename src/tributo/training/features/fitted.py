"""Portable, bounded state for fitted tabular feature preprocessing."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from tributo._common.ray_options import (
    RayOptions,
    native_options,
    scopes,
    serialize_ray_options,
)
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

    _serialize_ray_options = model_serializer(mode="wrap")(serialize_ray_options)
    ray_options: RayOptions = Field(default_factory=dict, validate_default=True)
    features: tuple[Feature, ...] = Field(min_length=1)
    model_input_order: Literal["fitted"] | None = None
    max_categories: int = Field(default=10000, ge=1)
    max_state_bytes: int = Field(default=1_000_000, ge=1)

    @model_validator(mode="after")
    def _unique_features(self) -> PreprocessingSpec:
        scopes(
            self.ray_options, "fit_map_batches", "map_batches", "aggregate", "groupby"
        )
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


def _categorical_values(values: pd.Series) -> pd.Series:
    """Unwrap categorical values without converting them to strings."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        return values.astype(object)
    return values


@PublicAPI(stability="alpha")
class FittedPreprocessing(_Contract):
    """Frozen operations and model-feature order, containing no executable code."""

    _serialize_ray_options = model_serializer(mode="wrap")(serialize_ray_options)
    ray_options: RayOptions = Field(default_factory=dict, validate_default=True)
    schema_version: Literal[1] = 1
    features: tuple[FeatureState, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_names(self) -> FittedPreprocessing:
        scopes(self.ray_options, "map_batches")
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
        """Transform a batch, preserving non-feature columns and row order."""
        if not batch.columns.is_unique:
            raise ValueError("input columns must be unique")
        raw = {feature.name for feature in self.features}
        missing = raw.difference(batch.columns)
        if missing:
            raise ValueError(f"missing input features: {sorted(missing)}")
        passthrough = [column for column in batch.columns if column not in raw]
        if set(passthrough).intersection(self.output_columns):
            raise ValueError("transformed features collide with retained input columns")
        result: dict[str, Any] = {}
        for feature in self.features:
            values = batch[feature.name]
            if isinstance(feature, NumericState):
                numeric = pd.to_numeric(values, errors="raise").astype("float64")
                numeric = numeric.fillna(feature.fill_value)
                if not np.isfinite(numeric.to_numpy()).all():
                    raise ValueError(f"non-finite values in feature {feature.name!r}")
                with np.errstate(over="ignore", invalid="ignore"):
                    output = ((numeric - feature.mean) / feature.scale).astype(
                        "float32"
                    )
                if not np.isfinite(output.to_numpy()).all():
                    raise ValueError(f"feature {feature.name!r} overflows float32")
                result[feature.name] = output
            else:
                values = _categorical_values(values).fillna(feature.fill_value)
                if not values.map(lambda value: isinstance(value, str)).all():
                    raise ValueError(f"feature {feature.name!r} must contain strings")
                indices = pd.Index(feature.categories).get_indexer(values)
                if feature.unknown == "error" and (indices < 0).any():
                    raise ValueError(f"unknown category in feature {feature.name!r}")
                if feature.encoding == "ordinal":
                    result[feature.name] = indices.astype("int64")
                else:
                    for i in range(len(feature.categories)):
                        result[f"{feature.name}__onehot_{i}"] = (indices == i).astype(
                            "float32"
                        )
        for name in passthrough:
            result[name] = batch[name]
        return pd.DataFrame(result, index=batch.index)


def _numeric_batch(batch: pd.DataFrame, *, name: str) -> pd.DataFrame:
    values = pd.to_numeric(batch[name], errors="raise").astype("float64")
    if np.isinf(values.to_numpy()).any():
        raise ValueError(f"non-finite values in feature {name!r}")
    return pd.DataFrame({name: values})


def _categorical_batch(batch: pd.DataFrame, *, name: str) -> pd.DataFrame:
    values = _categorical_values(batch[name])
    nonnull = values[values.notna()]
    if not nonnull.map(lambda value: isinstance(value, str)).all():
        raise ValueError(f"feature {name!r} must contain strings")
    return pd.DataFrame({name: values.where(values.notna(), None)})


def _fill_numeric(batch: pd.DataFrame, *, name: str, fill: float) -> pd.DataFrame:
    return pd.DataFrame({name: batch[name].fillna(fill)})


def _fill_categorical(batch: pd.DataFrame, *, name: str, fill: str) -> pd.DataFrame:
    return pd.DataFrame({name: _categorical_values(batch[name]).fillna(fill)})


def _drop_missing(batch: pd.DataFrame, *, name: str) -> pd.DataFrame:
    return batch.dropna(subset=[name])


@PublicAPI(stability="alpha")
def fit_preprocessing(dataset: Any, spec: PreprocessingSpec) -> FittedPreprocessing:
    """Fit bounded statistics on a Ray Dataset representing the training split.

    The caller supplies only the training dataset. Aggregates and a bounded
    vocabulary reach the driver; individual input rows do not.
    """
    from ray.data.aggregate import Mean, Std

    def fit_batch_options(**args: Any) -> dict[str, Any]:
        return native_options(
            "preprocessing.fit_map_batches",
            spec.ray_options.get("fit_map_batches", {}),
            {"batch_format": "pandas", "fn_kwargs": args},
            owned=("fn", "fn_args", "udf_modifying_row_count"),
        )

    group_options = native_options(
        "preprocessing.groupby", spec.ray_options.get("groupby", {}), owned=("key",)
    )
    if dataset.count() == 0:
        raise ValueError("training dataset is empty")
    states: list[NumericState | CategoricalState] = []
    for feature in spec.features:
        name = feature.name
        if isinstance(feature, NumericFeature):
            clean = dataset.select_columns([name]).map_batches(
                _numeric_batch, **fit_batch_options(name=name)
            )
            if feature.impute == "mean":
                fill = clean.mean(name)
                if fill is None or not np.isfinite(fill):
                    raise ValueError(f"feature {name!r} has no finite training values")
                fill = float(fill)
            else:
                assert feature.fill_value is not None
                fill = feature.fill_value
            mean, scale = 0.0, 1.0
            if feature.scale == "standard":
                filled = clean.map_batches(
                    _fill_numeric,
                    **fit_batch_options(name=name, fill=fill),
                )
                stats = filled.aggregate(
                    Mean(name, alias_name="mean"),
                    Std(name, ddof=0, alias_name="std"),
                    **native_options(
                        "preprocessing.aggregate",
                        spec.ray_options.get("aggregate", {}),
                        owned=("aggs",),
                    ),
                )
                mean, scale = float(stats["mean"]), float(stats["std"])
                if not np.isfinite(mean) or not np.isfinite(scale):
                    raise ValueError(f"invalid training statistics for {name!r}")
                if scale == 0:
                    scale = 1.0
            states.append(
                NumericState(name=name, fill_value=fill, mean=mean, scale=scale)
            )
        else:
            clean = dataset.select_columns([name]).map_batches(
                _categorical_batch, **fit_batch_options(name=name)
            )
            if feature.impute == "mode":
                counts = (
                    clean.map_batches(_drop_missing, **fit_batch_options(name=name))
                    .groupby(name, **group_options)
                    .count()
                )
                rows = counts.take(spec.max_categories + 1)
                if len(rows) > spec.max_categories:
                    raise ValueError(f"feature {name!r} exceeds max_categories")
                if not rows:
                    raise ValueError(f"feature {name!r} has no training categories")
                fill = min(rows, key=lambda row: (-row["count()"], row[name]))[name]
            else:
                assert feature.fill_value is not None
                fill = feature.fill_value
            filled = clean.map_batches(
                _fill_categorical,
                **fit_batch_options(name=name, fill=fill),
            )
            rows = (
                filled.groupby(name, **group_options)
                .count()
                .take(spec.max_categories + 1)
            )
            categories = tuple(sorted({row[name] for row in rows} | {fill}))
            if len(categories) > spec.max_categories:
                raise ValueError(f"feature {name!r} exceeds max_categories")
            states.append(
                CategoricalState(
                    name=name,
                    fill_value=fill,
                    categories=categories,
                    encoding=feature.encoding,
                    unknown=feature.unknown,
                )
            )
    state = FittedPreprocessing(
        features=tuple(states),
        ray_options={"map_batches": spec.ray_options["map_batches"]}
        if spec.ray_options.get("map_batches")
        else {},
    )
    if len(state.canonical_bytes()) > spec.max_state_bytes:
        raise ValueError("fitted state exceeds max_state_bytes")
    return state


@PublicAPI(stability="alpha")
def apply_preprocessing(dataset: Any, state: FittedPreprocessing) -> Any:
    """Apply an already-fitted state to a Ray Dataset without refitting."""
    if not isinstance(state, FittedPreprocessing):
        raise TypeError("state must be a FittedPreprocessing")
    return dataset.map_batches(
        state.transform_batch,
        **native_options(
            "preprocessing.map_batches",
            state.ray_options.get("map_batches", {}),
            {"batch_format": "pandas", "udf_modifying_row_count": False},
            owned=("fn", "fn_args", "fn_kwargs"),
        ),
    )


@PublicAPI(stability="alpha")
def fit_and_apply_roles(
    datasets: Mapping[str, Any], spec: PreprocessingSpec
) -> tuple[FittedPreprocessing, dict[str, Any]]:
    """Fit using only the train role and apply the result to each named role."""
    if "train" not in datasets:
        raise ValueError("preprocessing requires an explicit train role")
    state = fit_preprocessing(datasets["train"], spec)
    return state, {
        role: apply_preprocessing(dataset, state) for role, dataset in datasets.items()
    }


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
