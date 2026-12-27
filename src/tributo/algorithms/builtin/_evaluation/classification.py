"""Streaming classification metrics over explicitly ordered classes."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from numbers import Integral
from typing import Any, cast

from ._common import finite, pairs, ratio, require_rows

_MAX_THRESHOLDS = 256
_MAX_CLASSES = 256
_LOG_EPSILON = 1e-15


def _scores(tp: int, fp: int, fn: int, support: int) -> dict[str, Any]:
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    values = {"precision": precision, "recall": recall, "f1": f1}
    return {
        **values,
        "support": support,
        "undefined_metrics": [name for name, value in values.items() if value is None],
    }


def _roc_curve(
    thresholds: Sequence[float], counts: Sequence[Sequence[int]]
) -> dict[str, Any]:
    roc = [
        {"threshold": threshold, "fpr": ratio(fp, fp + tn), "tpr": ratio(tp, tp + fn)}
        for threshold, (tn, fp, fn, tp) in zip(thresholds, counts, strict=True)
    ]
    positives = counts[0][2] + counts[0][3]
    negatives = counts[0][0] + counts[0][1]
    auc = None
    points = list(reversed(roc))
    if positives and negatives:
        points.insert(0, {"threshold": None, "fpr": 0.0, "tpr": 0.0})
        points.append({"threshold": None, "fpr": 1.0, "tpr": 1.0})
        auc = sum(
            (cast(float, right["fpr"]) - cast(float, left["fpr"]))
            * (cast(float, left["tpr"]) + cast(float, right["tpr"]))
            / 2
            for left, right in zip(points, points[1:])
        )
    return {
        "status": "ok" if auc is not None else "undefined_single_class",
        "points": points,
        "auc": auc,
        "auc_method": "threshold_trapezoid_approximate",
    }


class BinaryClassificationEvaluator:
    """Evaluate probabilities for label 1 at caller-selected thresholds."""

    def __init__(self, thresholds: Sequence[float]) -> None:
        if len(thresholds) > _MAX_THRESHOLDS:
            raise ValueError("at most 256 thresholds are allowed")
        values = sorted({finite(value, "threshold") for value in thresholds})
        if (
            not values
            or len(values) > _MAX_THRESHOLDS
            or any(value < 0 or value > 1 for value in values)
        ):
            raise ValueError("thresholds must contain 1 to 256 values in [0, 1]")
        self.thresholds = values
        self.counts = [[0, 0, 0, 0] for _ in values]  # TN, FP, FN, TP
        self.count = 0
        self.log_loss = 0.0

    def update(self, labels: Iterable[Any], probabilities: Iterable[Any]) -> None:
        for label, raw in pairs(labels, probabilities):
            label = finite(label, "label")
            if label not in (0, 1):
                raise ValueError("binary labels must be 0 or 1")
            probability = finite(raw, "probability")
            if not 0 <= probability <= 1:
                raise ValueError("probability must be in [0, 1]")
            label = int(label)
            clipped = min(1 - _LOG_EPSILON, max(_LOG_EPSILON, probability))
            self.log_loss -= math.log(clipped if label else 1 - clipped)
            self.count += 1
            for threshold, counts in zip(self.thresholds, self.counts, strict=True):
                predicted = int(probability >= threshold)
                counts[label * 2 + predicted] += 1

    def report(self) -> dict[str, Any]:
        require_rows(self.count)
        rows = []
        for threshold, (tn, fp, fn, tp) in zip(
            self.thresholds, self.counts, strict=True
        ):
            metrics = _scores(tp, fp, fn, tp + fn)
            rows.append(
                {
                    "threshold": threshold,
                    "confusion_matrix": [[tn, fp], [fn, tp]],
                    "accuracy": (tn + tp) / self.count,
                    **metrics,
                }
            )

        return {
            "schema_version": 1,
            "task": "binary_classification",
            "sample_count": self.count,
            "positive_label": 1,
            "score_type": "probability",
            "threshold_rule": ">=",
            "log_loss": self.log_loss / self.count,
            "log_loss_clip": _LOG_EPSILON,
            "thresholds": rows,
            "roc": _roc_curve(self.thresholds, self.counts),
        }


def _averages(rows: list[dict[str, Any]], count: int) -> dict[str, Any]:
    aggregates: dict[str, Any] = {}
    for metric in ("precision", "recall", "f1"):
        values = [row[metric] for row in rows]
        aggregates[metric] = {
            "macro": sum(values) / len(values)
            if all(v is not None for v in values)
            else None,
            "weighted": sum(
                row[metric] * row["support"] for row in rows if row["support"]
            )
            / count
            if all(row[metric] is not None for row in rows if row["support"])
            else None,
        }
    return aggregates


class MulticlassClassificationEvaluator:
    """Evaluate class probabilities in caller-declared column order."""

    def __init__(self, classes: Sequence[int]) -> None:
        self.classes = tuple(classes)
        if (
            not 2 <= len(self.classes) <= _MAX_CLASSES
            or any(
                not isinstance(value, Integral) or isinstance(value, bool)
                for value in self.classes
            )
            or len(set(self.classes)) != len(self.classes)
        ):
            raise ValueError("classes must contain 2 to 256 unique integers")
        self.classes = tuple(int(value) for value in self.classes)
        self.index = {label: index for index, label in enumerate(self.classes)}
        self.matrix = [[0] * len(self.classes) for _ in self.classes]
        self.count = 0
        self.log_loss = 0.0

    def update(
        self, labels: Iterable[Any], probabilities: Iterable[Sequence[Any]]
    ) -> None:
        for label, raw_scores in pairs(labels, probabilities):
            if isinstance(label, Integral) and not isinstance(label, bool):
                label = int(label)
            else:
                label = finite(label, "label")
            if label not in self.index:
                raise ValueError("label is outside the declared classes")
            scores = [finite(value, "probability") for value in raw_scores]
            if (
                len(scores) != len(self.classes)
                or any(not 0 <= p <= 1 for p in scores)
                or not math.isclose(sum(scores), 1.0, rel_tol=1e-6, abs_tol=1e-6)
            ):
                raise ValueError("probabilities must match classes and sum to one")
            actual = self.index[int(label)]
            predicted = max(range(len(scores)), key=scores.__getitem__)
            self.matrix[actual][predicted] += 1
            self.log_loss -= math.log(max(_LOG_EPSILON, scores[actual]))
            self.count += 1

    def report(self) -> dict[str, Any]:
        require_rows(self.count)
        rows = []
        for i, label in enumerate(self.classes):
            tp = self.matrix[i][i]
            support = sum(self.matrix[i])
            fp = sum(row[i] for row in self.matrix) - tp
            rows.append({"label": label, **_scores(tp, fp, support - tp, support)})
        aggregates = _averages(rows, self.count)
        return {
            "schema_version": 1,
            "task": "multiclass_classification",
            "sample_count": self.count,
            "classes": list(self.classes),
            "confusion_matrix": [row.copy() for row in self.matrix],
            "accuracy": sum(self.matrix[i][i] for i in range(len(self.classes)))
            / self.count,
            "log_loss": self.log_loss / self.count,
            "log_loss_clip": _LOG_EPSILON,
            "per_class": rows,
            "averages": aggregates,
        }
