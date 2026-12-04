"""Deterministic held-out data and assertions for XGBoost quality gates."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

FEATURE_NAMES = ("signal", "noise")
MODEL_PARAMS = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "max_depth": 2,
    "eta": 0.2,
    "min_child_weight": 1,
    "seed": 7,
    "nthread": 1,
    "eval_metric": "logloss",
}
TRAINING_OPTIONS = {
    "num_rounds": 40,
    "early_stopping_rounds": 6,
    "maximize": False,
}
QUALITY_THRESHOLDS = {"max_log_loss": 0.15, "min_roc_auc": 0.98}


def quality_data() -> dict[str, pd.DataFrame]:
    """Return disjoint splits with one informative and one independent feature."""
    splits = {}
    offset = 0
    for index, (role, count) in enumerate(
        (("train", 1025), ("validation", 257), ("test", 513))
    ):
        generator = np.random.default_rng(2026 + index)
        labels = generator.permutation(np.arange(count) % 2).astype(np.int64)
        magnitude = generator.uniform(0.25, 2.0, count)
        signal = ((2 * labels - 1) * magnitude).astype(np.float32)
        splits[role] = pd.DataFrame(
            {
                "id": np.arange(offset, offset + count, dtype=np.int64),
                "noise": generator.uniform(-2.0, 2.0, count).astype(np.float32),
                "signal": signal,
                "label": labels,
            }
        )
        offset += count
    return splits


def quality_metrics(labels: Any, probabilities: Any) -> dict[str, float]:
    """Compute global binary metrics independently from training reports."""
    return {
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }


def assert_quality(metrics: Mapping[str, float]) -> None:
    """Enforce the calibrated fixture bounds with actionable failure values."""
    assert metrics["log_loss"] <= QUALITY_THRESHOLDS["max_log_loss"], (
        f"held-out log_loss={metrics['log_loss']} exceeds "
        f"{QUALITY_THRESHOLDS['max_log_loss']}"
    )
    assert metrics["roc_auc"] >= QUALITY_THRESHOLDS["min_roc_auc"], (
        f"held-out roc_auc={metrics['roc_auc']} is below "
        f"{QUALITY_THRESHOLDS['min_roc_auc']}"
    )
