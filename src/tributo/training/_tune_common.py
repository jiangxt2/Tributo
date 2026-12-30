"""Shared helpers for Ray Tune execution."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from numbers import Real
from typing import Any

from ray.tune.schedulers import FIFOScheduler, HyperBandScheduler, TrialScheduler

from tributo._common.ray_options import native_options
from tributo.exceptions import JobExecutionError

_MISSING_METRIC = object()

_DISTRIBUTION_SEARCH_PATHS = frozenset(
    {
        "ray.num_workers",
        "ray.use_gpu",
        "ray.resources_per_worker",
        "ray.backend",
        "ray.storage_path",
        "runtime",
    }
)

# Scheduler mapping (lazy instantiation to avoid unnecessary imports)
_SCHEDULER_MAP: dict[str, Callable[..., TrialScheduler]] = {
    "fifo": FIFOScheduler,
    "hyperband": HyperBandScheduler,
}

# Search algorithm mapping (lazy instantiation)
_SEARCH_ALG_MAP: dict[str, Any] = {
    # ``None`` lets Ray create its default BasicVariantGenerator with the
    # configured max_concurrent_trials value.
    "random": None,
}


def _get_bayesopt_search(metric: str, mode: str, options: Mapping[str, Any]) -> Any:
    """Get a BayesOpt search algorithm instance (optional dependency)."""
    try:
        from ray.tune.search.bayesopt import BayesOptSearch

        return BayesOptSearch(
            **native_options(
                "tune.search_alg",
                options,
                {"metric": metric, "mode": mode},
                owned=("space", "metric", "mode"),
            )
        )
    except ImportError as err:
        raise ImportError(
            "bayesian-optimization is required for BayesOpt search algorithm. "
            "Install with: pip install bayesian-optimization"
        ) from err


_SEARCH_ALG_MAP["bayesopt"] = _get_bayesopt_search


def _metric_value_type(value: object) -> str:
    """Return a safe type description without rendering a metric value."""
    if value is _MISSING_METRIC:
        return "missing"
    return type(value).__name__


def _normalize_target_metric(
    metric: str,
    value: object,
    *,
    location: str,
) -> float:
    """Convert one target metric candidate to a finite Python float."""
    value_type = _metric_value_type(value)
    if isinstance(value, bool) or not isinstance(value, Real):
        raise JobExecutionError(
            f"Ray Tune target metric {metric!r} at {location} must be a finite "
            f"real scalar; received value type {value_type!r}."
        )
    try:
        normalized = float(value)
    except Exception as exc:
        raise JobExecutionError(
            f"Ray Tune target metric {metric!r} at {location} could not be "
            f"converted to float; received value type {value_type!r}."
        ) from exc
    if not math.isfinite(normalized):
        raise JobExecutionError(
            f"Ray Tune target metric {metric!r} at {location} must be finite; "
            f"received value type {value_type!r}."
        )
    return normalized


def _extract_target_metric(result: object, metric: str) -> float:
    """Extract and validate the configured target metric from a result mapping.

    The Tune boundary supports direct metric mappings and the nested
    ``result["metrics"]`` compatibility shape. A metric present in both
    locations is accepted only when both values normalize to the same finite
    Python float.
    """
    if not isinstance(result, Mapping):
        raise JobExecutionError(
            f"Ray Tune target metric {metric!r} is missing because the trial "
            f"result has value type {type(result).__name__!r}, not a mapping."
        )

    top_value = result.get(metric, _MISSING_METRIC)
    nested_metrics = result.get("metrics")
    # A top-level ``metrics`` mapping is the compatibility container, not a
    # scalar candidate when the configured metric itself is named ``metrics``.
    if metric == "metrics" and isinstance(top_value, Mapping):
        top_value = _MISSING_METRIC
    nested_value = (
        nested_metrics.get(metric, _MISSING_METRIC)
        if isinstance(nested_metrics, Mapping)
        else _MISSING_METRIC
    )

    if top_value is _MISSING_METRIC and nested_value is _MISSING_METRIC:
        raise JobExecutionError(
            f"Ray Tune target metric {metric!r} is missing from the supported "
            "trial result locations (top level and nested 'metrics' mapping); "
            "received value type 'missing'."
        )

    top_metric = (
        _normalize_target_metric(metric, top_value, location="result top level")
        if top_value is not _MISSING_METRIC
        else None
    )
    nested_metric = (
        _normalize_target_metric(
            metric,
            nested_value,
            location="nested 'metrics' mapping",
        )
        if nested_value is not _MISSING_METRIC
        else None
    )

    if top_metric is not None and nested_metric is not None:
        if top_metric != nested_metric:
            raise JobExecutionError(
                f"Ray Tune target metric {metric!r} is ambiguous: the result "
                "top level and nested 'metrics' mapping contain different finite values "
                f"with types {_metric_value_type(top_value)!r} and "
                f"{_metric_value_type(nested_value)!r}."
            )
        return top_metric
    if top_metric is not None:
        return top_metric
    assert nested_metric is not None
    return nested_metric


def _join_storage_path(root: str, *components: str) -> str:
    """Join local or URI storage paths without changing their scheme."""
    suffix = "/".join(component.strip("/") for component in components)
    if not root:
        return suffix
    return f"{root.rstrip('/')}/{suffix}"
