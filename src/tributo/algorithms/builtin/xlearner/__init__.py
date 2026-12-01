"""Official distributed X-Learner with lazy runtime exports."""

from __future__ import annotations

from typing import Any

from tributo.algorithms.builtin.xlearner.descriptor import X_LEARNER_DESCRIPTOR

_LAZY_EXPORTS = {
    "evaluate_rct_predictions": (
        "tributo.algorithms.builtin.xlearner.rct_metrics",
        "evaluate_rct_predictions",
    ),
    "RCTEvaluationResult": (
        "tributo.algorithms.builtin.xlearner.rct_metrics",
        "RCTEvaluationResult",
    ),
    "DistributedXLearner": (
        "tributo.algorithms.builtin.xlearner.algorithm",
        "DistributedXLearner",
    ),
    "XLearnerModel": ("tributo.algorithms.builtin.xlearner.model", "XLearnerModel"),
    "evaluate_cate_predictions": (
        "tributo.algorithms.builtin.xlearner.truth_metrics",
        "evaluate_cate_predictions",
    ),
    "CATEEvaluationResult": (
        "tributo.algorithms.builtin.xlearner.truth_metrics",
        "CATEEvaluationResult",
    ),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = value
    return value


__all__ = [
    "DistributedXLearner",
    "XLearnerModel",
    "X_LEARNER_DESCRIPTOR",
    "CATEEvaluationResult",
    "evaluate_cate_predictions",
    "RCTEvaluationResult",
    "evaluate_rct_predictions",
]
