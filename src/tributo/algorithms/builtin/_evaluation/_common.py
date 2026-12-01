"""Shared validation and portable metric helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from numbers import Real
from typing import Any


def finite(value: object, name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def pairs(
    labels: Iterable[Any], predictions: Iterable[Any]
) -> Iterator[tuple[Any, Any]]:
    try:
        yield from zip(labels, predictions, strict=True)
    except ValueError as exc:
        raise ValueError("labels and predictions must have equal lengths") from exc


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def require_rows(count: int) -> None:
    if not count:
        raise ValueError("evaluation requires at least one row")
