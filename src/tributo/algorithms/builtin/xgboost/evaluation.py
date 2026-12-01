"""Evaluate an XGBoost checkpoint over caller-provided batches."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tributo.algorithms.builtin._evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
    RegressionEvaluator,
)


@dataclass(frozen=True)
class CheckpointEvaluation:
    """Explicit structured callback result, distinct from legacy metric mappings."""

    metrics: Mapping[str, float]
    report: Mapping[str, Any]


def evaluate_xgboost(
    booster: Any,
    *,
    feature_names: Sequence[str],
    batches: Iterable[tuple[Any, Iterable[Any]]],
    thresholds: Sequence[float] = (0.5,),
    importance_type: str | None = None,
) -> CheckpointEvaluation:
    """Evaluate batches of ordered features and labels using a checkpoint Booster."""
    import numpy as np

    from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost

    validate_xgboost()
    import xgboost

    names = tuple(feature_names)
    if (
        not names
        or len(set(names)) != len(names)
        or len(names) != booster.num_features()
    ):
        raise ValueError("feature names must match the Booster width")
    if booster.feature_names is not None and tuple(booster.feature_names) != names:
        raise ValueError("feature names must match the Booster order")
    learner = json.loads(booster.save_config())["learner"]
    objective = learner["objective"]["name"]
    if objective == "binary:logistic":
        evaluator: Any = BinaryClassificationEvaluator(thresholds)
    elif objective == "multi:softprob":
        evaluator = MulticlassClassificationEvaluator(
            tuple(range(int(learner["learner_model_param"]["num_class"])))
        )
    elif objective == "reg:squarederror":
        evaluator = RegressionEvaluator()
    else:
        raise ValueError("unsupported XGBoost evaluation objective")

    for features, labels in batches:
        columns = getattr(features, "columns", None)
        if columns is not None and tuple(columns) != names:
            raise ValueError("batch feature order must match the checkpoint")
        values = np.asarray(features)
        if values.ndim != 2 or values.shape[1] != len(names):
            raise ValueError("batch feature shape must match the checkpoint")
        matrix = xgboost.DMatrix(values, feature_names=booster.feature_names)
        evaluator.update(labels, booster.predict(matrix))
    report = evaluator.report()
    report["objective"] = objective
    if importance_type is not None:
        if importance_type not in {
            "weight",
            "gain",
            "cover",
            "total_gain",
            "total_cover",
        }:
            raise ValueError("unsupported XGBoost feature importance type")
        if learner["gradient_booster"]["name"] not in {"gbtree", "dart"}:
            raise ValueError("feature importance requires a tree Booster")
        raw = booster.get_score(importance_type=importance_type)
        native_names = tuple(
            booster.feature_names or (f"f{i}" for i in range(len(names)))
        )
        report["feature_importance"] = {
            "type": importance_type,
            "values": {
                name: float(raw.get(native, 0.0))
                for name, native in zip(names, native_names, strict=True)
            },
        }
    metrics = {"sample_count": float(report["sample_count"])}
    if "log_loss" in report:
        metrics["log_loss"] = float(report["log_loss"])
    if "accuracy" in report:
        metrics["accuracy"] = float(report["accuracy"])
    if "rmse" in report:
        metrics["rmse"] = float(report["rmse"])
    return CheckpointEvaluation(metrics=metrics, report=report)


__all__ = ["CheckpointEvaluation", "evaluate_xgboost"]
