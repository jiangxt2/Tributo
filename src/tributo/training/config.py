"""Configuration overrides shared by portable Ray Tune trials."""

from collections.abc import Mapping
from typing import Any

from tributo._common.immutable import deep_thaw
from tributo.exceptions import JobConfigurationError


def apply_dot_overrides(
    config: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply dot-path overrides to *config*.  Neither input is modified.

    Example::

        apply_dot_overrides(
            {"model": {"max_depth": 3}},
            {"model.max_depth": 7},
        )  →  {"model": {"max_depth": 7}}

    Raises:
        JobConfigurationError: Invalid dot-path or non-mapping intermediate.
    """
    result: dict[str, Any] = deep_thaw(config)
    for path, value in overrides.items():
        _validate_dot_path(path)
        keys = path.split(".")
        target: dict[str, Any] = result
        for key in keys[:-1]:
            if key not in target:
                target[key] = {}
            elif not isinstance(target[key], dict):
                raise JobConfigurationError(
                    f"Cannot descend through non-mapping path segment "
                    f"{key!r} (path={path!r})"
                )
            target = target[key]
        target[keys[-1]] = deep_thaw(value)
    return result


def _validate_dot_path(path: str) -> None:
    if not isinstance(path, str) or not path:
        raise JobConfigurationError(
            f"Invalid dot-path: {path!r} (must be a non-empty string)"
        )
    if ".." in path or path.startswith(".") or path.endswith("."):
        raise JobConfigurationError(f"Invalid dot-path: {path!r} (empty segment)")
