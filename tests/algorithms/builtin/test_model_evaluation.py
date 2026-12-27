"""Mathematical contract for reusable supervised evaluation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_squared_error,
    r2_score,
)

from tributo.algorithms.builtin._evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
    RegressionEvaluator,
)


@pytest.mark.parametrize("split", [1, 4])
def test_binary_report_matches_reference_across_batches(split: int) -> None:
    labels = [0, 1, 0, 1]
    probabilities = [0.2, 0.5, 0.6, 0.9]
    evaluator = BinaryClassificationEvaluator([0.5, 0.8, 0.5])
    for i in range(0, len(labels), split):
        evaluator.update(labels[i : i + split], probabilities[i : i + split])
    report = evaluator.report()
    row = report["thresholds"][0]
    predicted = [int(value >= 0.5) for value in probabilities]
    assert row["confusion_matrix"] == [[1, 1], [0, 2]]
    assert row["accuracy"] == accuracy_score(labels, predicted)
    assert row["f1"] == f1_score(labels, predicted)
    assert report["log_loss"] == pytest.approx(log_loss(labels, probabilities))
    assert report["roc"]["auc"] == pytest.approx(0.875)
    assert report["roc"]["auc_method"] == "threshold_trapezoid_approximate"
    points = report["roc"]["points"]
    assert points[0] == {"threshold": None, "fpr": 0.0, "tpr": 0.0}
    assert points[-1] == {"threshold": None, "fpr": 1.0, "tpr": 1.0}
    area = sum(
        (right["fpr"] - left["fpr"]) * (left["tpr"] + right["tpr"]) / 2
        for left, right in zip(points, points[1:])
    )
    assert area == pytest.approx(report["roc"]["auc"])


def test_multiclass_and_regression_match_reference() -> None:
    labels = [2, 1, 0, 2]
    probabilities = [[0.1, 0.2, 0.7], [0.1, 0.8, 0.1], [0.5, 0.3, 0.2], [0.2, 0.6, 0.2]]
    multiclass = MulticlassClassificationEvaluator([0, 1, 2])
    multiclass.update(labels[:2], probabilities[:2])
    multiclass.update(labels[2:], probabilities[2:])
    report = multiclass.report()
    predictions = np.argmax(probabilities, axis=1)
    assert report["accuracy"] == accuracy_score(labels, predictions)
    assert report["log_loss"] == pytest.approx(
        log_loss(labels, probabilities, labels=[0, 1, 2])
    )
    assert report["averages"]["f1"]["macro"] == pytest.approx(
        f1_score(labels, predictions, average="macro")
    )

    regression = RegressionEvaluator()
    regression.update([1, 2], [1.5, 1.5])
    regression.update([4], [3])
    result = regression.report()
    assert result["mse"] == pytest.approx(mean_squared_error([1, 2, 4], [1.5, 1.5, 3]))
    assert result["r2"] == pytest.approx(r2_score([1, 2, 4], [1.5, 1.5, 3]))


@pytest.mark.parametrize("integer_type", [int, np.int64])
def test_multiclass_preserves_large_integer_labels(
    integer_type: Callable[[int], Any],
) -> None:
    base = 2**53
    evaluator = MulticlassClassificationEvaluator([base, base + 1])
    evaluator.update([integer_type(base + 1)], [[0.0, 1.0]])
    report = evaluator.report()
    assert report["confusion_matrix"] == [[0, 0], [0, 1]]
    assert report["accuracy"] == 1.0

    unknown = MulticlassClassificationEvaluator([base, base + 2])
    with pytest.raises(ValueError, match="outside the declared classes"):
        unknown.update([integer_type(base + 1)], [[1.0, 0.0]])


@pytest.mark.parametrize(
    "factory",
    [
        LogisticRegression,
        lambda: RandomForestClassifier(n_estimators=3, random_state=1),
    ],
)
def test_classifier_predictions_reuse_binary_evaluation(
    factory: Callable[[], Any],
) -> None:
    model = factory()
    features = np.array([[-2], [-1], [1], [2]])
    labels = np.array([0, 0, 1, 1])
    model.fit(features, labels)
    evaluator = BinaryClassificationEvaluator([0.5])
    evaluator.update(
        labels, model.predict_proba(features)[:, list(model.classes_).index(1)]
    )
    assert evaluator.report()["sample_count"] == 4


def test_undefined_and_invalid_inputs() -> None:
    binary = BinaryClassificationEvaluator([0.5])
    binary.update([1, 1], [0.5, 0.6])
    assert binary.report()["roc"]["auc"] is None
    assert binary.report()["roc"]["status"] == "undefined_single_class"
    regression = RegressionEvaluator()
    regression.update([2, 2], [2, 3])
    assert regression.report()["r2"] is None
    with pytest.raises(ValueError):
        BinaryClassificationEvaluator([float("nan")])
    with pytest.raises(ValueError):
        BinaryClassificationEvaluator([0.5]).update([0, 1], [0.2])
    with pytest.raises(ValueError):
        MulticlassClassificationEvaluator([0, 1, 2]).update([0], [[0.3, 0.3, 0.3]])
    with pytest.raises(ValueError):
        RegressionEvaluator().update([1], [float("inf")])


def test_missing_class_preserves_weighted_and_undefined_macro_scores() -> None:
    evaluator = MulticlassClassificationEvaluator([0, 1, 2])
    evaluator.update([0, 1], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    report = evaluator.report()
    for metric in ("precision", "recall", "f1"):
        assert report["per_class"][2][metric] is None
        assert report["averages"][metric] == {"macro": None, "weighted": 1.0}
