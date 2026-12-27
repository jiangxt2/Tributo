"""Streaming regression metrics."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from ._common import finite, pairs, require_rows


def _r2_score(count: int, squared_error: float, total_variation: float) -> float | None:
    if count < 2 or total_variation <= 0:
        return None
    r2 = 1 - squared_error / total_variation
    if not math.isfinite(r2):
        raise ValueError("regression R² is not finite")
    return r2


class RegressionEvaluator:
    """Calculate regression scores without retaining individual predictions."""

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.total_variation = 0.0
        self.squared_error = 0.0
        self.absolute_error = 0.0

    def update(self, labels: Iterable[Any], predictions: Iterable[Any]) -> None:
        for label, prediction in pairs(labels, predictions):
            actual = finite(label, "label")
            predicted = finite(prediction, "prediction")
            error = actual - predicted
            self.count += 1
            delta = actual - self.mean
            self.mean += delta / self.count
            self.total_variation += delta * (actual - self.mean)
            self.squared_error += error * error
            self.absolute_error += abs(error)
            if not all(
                math.isfinite(value)
                for value in (
                    self.mean,
                    self.total_variation,
                    self.squared_error,
                    self.absolute_error,
                )
            ):
                raise ValueError("regression statistics are not finite")

    def report(self) -> dict[str, Any]:
        require_rows(self.count)
        mse = self.squared_error / self.count
        r2 = _r2_score(self.count, self.squared_error, self.total_variation)
        return {
            "schema_version": 1,
            "task": "regression",
            "sample_count": self.count,
            "mae": self.absolute_error / self.count,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "r2": r2,
            "r2_status": "ok"
            if r2 is not None
            else "undefined_insufficient_or_constant_labels",
        }
