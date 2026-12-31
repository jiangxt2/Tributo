"""Executable config, input, output, and coverage contracts."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tributo.algorithms.api.errors import AlgorithmConfigurationError
from tributo.algorithms.builtin._worker_coverage import validate_fit_coverage


def validate_max_iter(value: object) -> int:
    """Validate the round limit shared by the iterative classical algorithms."""
    if type(value) is not int or value < 1:
        raise AlgorithmConfigurationError("max_iter must be a positive integer")
    return value


class ClassicalConfigValidator:
    """Validate the shared strict classical-algorithm configuration."""

    api_version = 1
    schema_digest = "5" * 64
    _ALLOWED = {
        "checkpoint",
        "C",
        "alpha",
        "class_prior",
        "class_weight",
        "feature_count",
        "fit_prior",
        "force_alpha",
        "learning_rate",
        "max_depth",
        "max_features",
        "n_estimators",
        "output",
        "runtime",
        "seed",
        "task",
        "task_count",
        "tolerance",
        "unit_count",
    }

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        unknown = sorted(set(value) - self._ALLOWED)
        if unknown:
            raise AlgorithmConfigurationError(
                f"unknown classical config keys: {unknown}"
            )
        return self._normalize(value)

    def _normalize(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        normalized = dict(value)
        if "max_iter" in normalized:
            validate_max_iter(normalized["max_iter"])
        task = normalized.get("task")
        if task is not None and task not in {"classification", "regression"}:
            raise ValueError("task must be classification or regression")
        for name, minimum in (
            ("n_estimators", 1),
            ("unit_count", 1),
            ("seed", 0),
            ("feature_count", 1),
            ("task_count", 1),
        ):
            item = normalized.get(name)
            if item is None:
                continue
            if not isinstance(item, int) or isinstance(item, bool) or item < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for numeric_name, numeric_minimum in (
            ("learning_rate", 0.0),
            ("tolerance", 0.0),
            ("C", 0.0),
        ):
            numeric_item = normalized.get(numeric_name)
            if numeric_item is None:
                continue
            if not isinstance(numeric_item, (int, float)) or isinstance(
                numeric_item, bool
            ):
                raise ValueError(
                    f"{numeric_name} must be greater than {numeric_minimum}"
                )
            normalized_item = float(numeric_item)
            if not isfinite(normalized_item):
                raise ValueError(f"{numeric_name} must be finite")
            if normalized_item <= numeric_minimum:
                raise ValueError(
                    f"{numeric_name} must be greater than {numeric_minimum}"
                )
            normalized[numeric_name] = normalized_item
        output = normalized.get("output")
        if output is not None and (
            not isinstance(output, Mapping)
            or not isinstance(output.get("bundle_uri"), str)
            or not output["bundle_uri"]
        ):
            raise ValueError("output.bundle_uri must be non-empty")
        runtime = normalized.get("runtime")
        if runtime is not None and not isinstance(runtime, Mapping):
            raise ValueError("runtime must be a mapping")
        return normalized


class _RandomForestConfigValidator(ClassicalConfigValidator):
    _ALLOWED = {
        "ccp_alpha",
        "class_weight",
        "criterion",
        "max_depth",
        "max_features",
        "max_leaf_nodes",
        "min_impurity_decrease",
        "min_samples_leaf",
        "min_samples_split",
        "min_weight_fraction_leaf",
        "monotonic_cst",
        "n_estimators",
        "output",
        "seed",
        "task",
    }

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        if reserved := sorted(set(value) & {"n_jobs", "random_state"}):
            raise AlgorithmConfigurationError(
                f"reserved Random Forest options: {reserved}"
            )
        if unsupported := sorted(set(value) - self._ALLOWED):
            raise AlgorithmConfigurationError(
                f"unsupported Random Forest options: {unsupported}"
            )
        return self._normalize(value)


class RandomForestJoblibConfigValidator(_RandomForestConfigValidator):
    """Validate options for the scikit-learn forest estimator."""

    _ALLOWED = _RandomForestConfigValidator._ALLOWED | {
        "bootstrap",
        "max_samples",
        "oob_score",
        "task_count",
        "verbose",
        "warm_start",
    }


class RandomForestEnsembleConfigValidator(_RandomForestConfigValidator):
    """Validate options for the decision trees and Tributo's ensemble runtime."""

    _ALLOWED = _RandomForestConfigValidator._ALLOWED | {
        "runtime",
        "splitter",
        "unit_count",
    }


class LinearRegressionConfigValidator(ClassicalConfigValidator):
    _ALLOWED = {
        "feature_count",
        "learning_rate",
        "max_iter",
        "output",
        "runtime",
        "seed",
        "tolerance",
    }


class LogisticRegressionConfigValidator(LinearRegressionConfigValidator):
    _ALLOWED = LinearRegressionConfigValidator._ALLOWED | {"C"}


class TabularInputValidator:
    """Validate one labeled train input without opening the data source."""

    api_version = 1
    schema_digest = "2" * 64

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        bindings = value.get("bindings")
        descriptors = value.get("descriptors")
        if not isinstance(bindings, list) or not isinstance(descriptors, Mapping):
            raise ValueError("tabular input requires bindings and descriptors")
        train = next(
            (
                binding
                for binding in bindings
                if isinstance(binding, Mapping) and binding.get("name") == "train"
            ),
            None,
        )
        if train is None or "train" not in descriptors:
            raise ValueError("tabular input requires the train role")
        label = train.get("label_name")
        if not isinstance(label, str) or not label:
            raise ValueError("classical training requires a label")
        return value


REALMLP_MAX_ROWS = 10_000
REALMLP_MAX_FEATURES = 64
REALMLP_MAX_CLASSES = 64


class _RealMLPOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    bundle_uri: str = Field(min_length=1)
    storage_profile: str | None = None


class RealMLPConfig(BaseModel):
    """Options for one bounded CPU fit with PyTabKit's internal validation split."""

    model_config = ConfigDict(extra="forbid", strict=True)
    task: Literal["classification", "regression"] = "classification"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    n_epochs: int = Field(default=256, ge=1, le=256)
    output: _RealMLPOutput


class RealMLPConfigValidator:
    config_model = RealMLPConfig
    api_version = 1
    schema_digest = "6" * 64

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        try:
            return self.config_model.model_validate(value).model_dump(exclude_none=True)
        except ValidationError as exc:
            issue = exc.errors(include_input=False, include_url=False)[0]
            path = ".".join(map(str, issue["loc"]))
            raise AlgorithmConfigurationError(
                f"Invalid RealMLP {path}: {issue['msg']}"
            ) from None


class RealMLPInputValidator(TabularInputValidator):
    schema_digest = "7" * 64

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        super().validate(value)
        bindings = value["bindings"]
        if len(bindings) != 1 or bindings[0].get("sample_weight_name"):
            raise AlgorithmConfigurationError(
                "RealMLP requires only an unweighted train input"
            )
        features = bindings[0]["feature_names"]
        if not 1 <= len(features) <= REALMLP_MAX_FEATURES:
            raise AlgorithmConfigurationError(
                f"RealMLP requires 1 to {REALMLP_MAX_FEATURES} features, got {len(features)}"
            )
        return value


class SklearnOutputValidator:
    """Require successful Bundle-backed fit output."""

    api_version = 1
    schema_digest = "3" * 64

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        if value.get("status") != "succeeded":
            raise ValueError("classical output requires successful execution")
        outputs = value.get("outputs")
        if not isinstance(outputs, Mapping) or not outputs.get("bundle_uri"):
            raise ValueError("classical output requires bundle_uri")
        return value


class DistributedCoverageValidator:
    """Require complete training input and evidence for the worker topology."""

    api_version = 1
    schema_digest = "4" * 64

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return validate_fit_coverage(
            value,
            "classical distributed input coverage is incomplete",
            "classical execution did not prove distributed training",
        )


__all__ = [
    "ClassicalConfigValidator",
    "DistributedCoverageValidator",
    "SklearnOutputValidator",
    "TabularInputValidator",
]
