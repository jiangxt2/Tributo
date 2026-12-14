"""Contracts for the official LightGBM integration."""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import cache
from typing import Any, cast

from tributo.algorithms.api.errors import AlgorithmConfigurationError
from tributo.algorithms.builtin._worker_coverage import validate_fit_coverage

_PARAMETER_NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_VALUE_DELIMITERS = frozenset("= \t\n\r\0")


@cache
def _native_parameter_aliases() -> dict[str, list[str]] | None:
    try:
        from lightgbm.basic import _ConfigAliases
    except ModuleNotFoundError as exc:
        if exc.name == "lightgbm":
            return None
        raise
    return cast(dict[str, list[str]], _ConfigAliases._get_all_param_aliases())


def _is_native_parameter_value(value: object, sequence_depth: int = 2) -> bool:
    # LightGBM packs scalars, lists, and one level of nested lists into one token.
    if isinstance(value, str):
        return _VALUE_DELIMITERS.isdisjoint(value)
    if isinstance(value, (list, tuple)):
        return sequence_depth > 0 and all(
            _is_native_parameter_value(item, sequence_depth - 1) for item in value
        )
    return value is None or isinstance(value, (bool, int, float))


def validate_lightgbm_model_options(
    model: Mapping[str, Any],
) -> dict[str, list[str]] | None:
    """Validate native parameter boundaries and use the local registry if available."""
    for key, value in model.items():
        if not _PARAMETER_NAME.fullmatch(key) or not _is_native_parameter_value(value):
            raise AlgorithmConfigurationError(
                f"LightGBM model option {key!r} must serialize as one native parameter"
            )
    for key in ("device_type", "device"):
        if key in model and model[key] != "cpu":
            raise AlgorithmConfigurationError(f"LightGBM model.{key} must be cpu")

    native_aliases = _native_parameter_aliases()
    if native_aliases is not None:
        native_keys = {key for aliases in native_aliases.values() for key in aliases}
        if unsupported := sorted(set(model) - native_keys - {"task"}):
            raise AlgorithmConfigurationError(
                f"unsupported LightGBM model keys: {unsupported}"
            )
    return native_aliases


class LightGBMConfigValidator:
    """Validate the bounded LightGBM configuration envelope."""

    api_version = 1
    schema_digest = "5" * 64
    # Canonical names and aliases of settings supplied by Tributo or Ray Train.
    # The objective and class count are accepted only under their validated names.
    _RESERVED_MODEL_KEYS = {
        "num_iterations",
        "n_iter",
        "nrounds",
        "max_iter",
        "num_tree",
        "num_round",
        "num_trees",
        "num_rounds",
        "n_estimators",
        "num_iteration",
        "num_boost_round",
        "tree_learner",
        "tree",
        "tree_type",
        "tree_learner_type",
        "pre_partition",
        "is_pre_partition",
        "num_machines",
        "num_machine",
        "local_listen_port",
        "port",
        "local_port",
        "machines",
        "nodes",
        "workers",
        "machine_list_filename",
        "mlist",
        "machine_list",
        "machine_list_file",
        "app",
        "loss",
        "application",
        "objective_type",
        "num_classes",
    }

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        allowed = {"data", "model", "output", "ray", "resource", "training"}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise AlgorithmConfigurationError(
                f"unknown LightGBM config keys: {unknown}"
            )
        for name in allowed:
            item = value.get(name)
            if item is not None and not isinstance(item, Mapping):
                raise ValueError(f"{name} must be a mapping")
        data = value.get("data")
        if (
            not isinstance(data, Mapping)
            or not isinstance(data.get("label_col"), str)
            or not data["label_col"]
        ):
            raise ValueError("LightGBM data.label_col is required")
        feature_columns = data.get("feature_columns")
        if feature_columns is not None and (
            not isinstance(feature_columns, (list, tuple))
            or not feature_columns
            or any(not isinstance(name, str) or not name for name in feature_columns)
        ):
            raise ValueError("LightGBM data.feature_columns must be non-empty names")
        model = value.get("model", {})
        if not isinstance(model, Mapping):
            raise ValueError("LightGBM model must be a mapping")
        if reserved := sorted(set(model) & self._RESERVED_MODEL_KEYS):
            raise AlgorithmConfigurationError(
                f"reserved LightGBM model keys: {reserved}"
            )
        validate_lightgbm_model_options(model)
        task = model.get("task")
        if task is not None and task not in {"classification", "regression"}:
            raise ValueError("LightGBM model.task must be classification or regression")
        objective = model.get("objective")
        if objective is not None and objective not in {
            "binary",
            "multiclass",
            "multiclassova",
            "multiclassova2",
            "regression",
        }:
            raise ValueError("LightGBM model.objective is outside the supported subset")
        if task == "classification" and objective == "regression":
            raise ValueError(
                "LightGBM classification conflicts with regression objective"
            )
        if task == "regression" and objective in {
            "binary",
            "multiclass",
            "multiclassova",
            "multiclassova2",
        }:
            raise ValueError(
                "LightGBM regression conflicts with classification objective"
            )
        num_class = model.get("num_class")
        if num_class is not None and (
            not isinstance(num_class, int)
            or isinstance(num_class, bool)
            or num_class < 2
        ):
            raise ValueError("LightGBM model.num_class must be at least two")
        if objective in {"multiclass", "multiclassova", "multiclassova2"} and (
            num_class is None
        ):
            raise ValueError("multiclass LightGBM requires model.num_class")
        if objective == "binary" and num_class is not None and num_class != 2:
            raise ValueError("binary LightGBM requires model.num_class=2")
        training = value.get("training", {})
        if not isinstance(training, Mapping):
            raise ValueError("LightGBM training must be a mapping")
        if unknown_training := sorted(set(training) - {"num_rounds"}):
            raise AlgorithmConfigurationError(
                f"unknown LightGBM training keys: {unknown_training}"
            )
        num_rounds = training.get("num_rounds", 10)
        if (
            not isinstance(num_rounds, int)
            or isinstance(num_rounds, bool)
            or not 1 <= num_rounds <= 10000
        ):
            raise ValueError("LightGBM training.num_rounds must be in [1, 10000]")
        ray = value.get("ray")
        if (
            not isinstance(ray, Mapping)
            or not isinstance(ray.get("storage_path"), str)
            or not ray["storage_path"]
        ):
            raise ValueError("LightGBM ray.storage_path is required")
        output = value.get("output")
        if (
            not isinstance(output, Mapping)
            or not isinstance(output.get("bundle_uri"), str)
            or not output["bundle_uri"]
        ):
            raise ValueError("LightGBM output.bundle_uri is required")
        return dict(value)


class LightGBMInputValidator:
    """Require one labeled Ray Data tabular input."""

    api_version = 1
    schema_digest = "6" * 64

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        bindings = value.get("bindings")
        descriptors = value.get("descriptors")
        if not isinstance(bindings, list) or not isinstance(descriptors, Mapping):
            raise ValueError("LightGBM input requires bindings and descriptors")
        binding = next(
            (
                item
                for item in bindings
                if isinstance(item, Mapping) and item.get("name") == "train"
            ),
            None,
        )
        if not isinstance(binding, Mapping) or not binding.get("feature_names"):
            raise ValueError("LightGBM input requires train feature columns")
        if not isinstance(binding.get("label_name"), str) or not binding["label_name"]:
            raise ValueError("LightGBM input requires a label")
        return value


class LightGBMOutputValidator:
    """Require successful Bundle-backed LightGBM output."""

    api_version = 1
    schema_digest = "7" * 64

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        outputs = value.get("outputs")
        if value.get("status") != "succeeded" or not isinstance(outputs, Mapping):
            raise ValueError("LightGBM output requires successful execution")
        if not outputs.get("bundle_uri"):
            raise ValueError("LightGBM output requires bundle_uri")
        return value


class LightGBMCoverageValidator:
    """Require complete framework-native training input and worker evidence."""

    api_version = 1
    schema_digest = "8" * 64

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return validate_fit_coverage(
            value,
            "LightGBM input coverage is incomplete",
            "LightGBM execution did not prove distribution",
        )


__all__ = [
    "LightGBMCoverageValidator",
    "LightGBMConfigValidator",
    "LightGBMInputValidator",
    "LightGBMOutputValidator",
]
