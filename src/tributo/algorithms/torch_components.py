"""Optional components for PyTorch algorithms that implement TorchRecipe."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

from tributo.algorithms.api.torch_metrics import TorchMetricSpec, TorchMetricState
from tributo.algorithms.api.torch_runtime import (
    TorchLossContribution,
    TorchMetricContribution,
)
from tributo.algorithms.spi.torch import TorchBatch, TorchBatchContext
from tributo.util.annotations import PublicAPI

if TYPE_CHECKING:
    import torch

__all__ = [
    "binary_accuracy",
    "binary_cross_entropy_loss",
    "binary_f1",
    "binary_precision",
    "binary_recall",
    "dense_column_batch",
    "huber_loss",
    "mean_absolute_error",
    "mean_absolute_error_loss",
    "mean_squared_error",
    "mean_squared_error_loss",
    "metric_states",
    "multiclass_accuracy",
    "multiclass_cross_entropy_loss",
]


@PublicAPI(stability="alpha")
def dense_column_batch(
    columns: Mapping[str, object],
    context: TorchBatchContext,
    *,
    feature_dtype: torch.dtype | None = None,
    target_dtype: torch.dtype | None = None,
) -> TorchBatch:
    """Stack bound scalar features in order and return one positional model input.

    Features have shape (rows, features) and targets have shape (rows, 1).
    Dtypes are inferred by PyTorch unless supplied explicitly. Equal-length
    empty columns are supported. Sample-weight bindings require a custom adapter.
    """
    import torch

    if not context.feature_names or context.label_name is None:
        raise ValueError("dense_column_batch requires named feature and label columns")
    if context.weight_name is not None:
        raise ValueError("dense_column_batch does not support sample-weight bindings")

    def as_column(name: str, dtype: torch.dtype | None) -> torch.Tensor:
        if name not in columns:
            raise ValueError(f"dense_column_batch is missing column {name!r}")
        column = torch.as_tensor(columns[name], dtype=dtype)
        if column.ndim != 1:
            raise ValueError(
                f"dense_column_batch column {name!r} must be one-dimensional"
            )
        return column

    targets = as_column(context.label_name, target_dtype)
    features = [as_column(name, feature_dtype) for name in context.feature_names]
    rows = targets.shape[0]
    if any(feature.shape[0] != rows for feature in features):
        raise ValueError("dense_column_batch requires columns of equal length")
    return TorchBatch(
        positional=(torch.stack(features, dim=1),),
        targets=targets.unsqueeze(1),
        local_rows=rows,
    )


def _check_binary_shapes(logits: torch.Tensor, targets: torch.Tensor) -> None:
    if logits.shape != targets.shape or (
        logits.ndim != 1 and (logits.ndim != 2 or logits.shape[1] != 1)
    ):
        raise ValueError(
            "binary logits and targets must have matching (rows,) or (rows, 1) shapes"
        )


@PublicAPI(stability="alpha")
def binary_cross_entropy_loss(
    logits: torch.Tensor, targets: torch.Tensor
) -> TorchLossContribution:
    """Return unweighted BCE with logits as a differentiable sum and row count.

    Supply one logit and one target in [0, 1] per row. Floating-point targets
    retain their dtype when passed to PyTorch. Empty tensors contribute a
    differentiable zero and a zero normalizer for distributed alignment.
    """
    import torch

    _check_binary_shapes(logits, targets)
    if not (targets.is_floating_point() or targets.is_complex()):
        targets = targets.to(dtype=logits.dtype)
    numerator = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="sum"
    )
    return TorchLossContribution(numerator, logits.shape[0])


@PublicAPI(stability="alpha")
def binary_accuracy(
    logits: torch.Tensor, targets: torch.Tensor
) -> TorchMetricContribution:
    """Return correct predictions and row count for binary labels of 0 or 1.

    A nonnegative logit predicts the positive class.
    """
    _check_binary_shapes(logits, targets)
    correct = (logits >= 0).eq(targets)
    return TorchMetricContribution(float(correct.sum().item()), logits.shape[0])


def _binary_positive_counts(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[int, int, int]:
    """Count true positives, predicted positives and actual positives."""
    import torch

    _check_binary_shapes(logits, targets)
    if not logits.is_floating_point():
        raise ValueError("binary logits must be floating-point values")
    if targets.is_complex():
        raise ValueError("binary targets must be 0 or 1")
    predicted = logits >= 0
    positive = targets == 1
    # Read validation flags and counts together to synchronize the device once.
    stats = torch.stack(
        (
            logits.isfinite().all(),
            (positive | (targets == 0)).all(),
            (predicted & positive).sum(),
            predicted.sum(),
            positive.sum(),
        )
    )
    finite, binary, true_positive, predicted_count, actual_count = stats.tolist()
    if not finite:
        raise ValueError("binary logits must be finite")
    if not binary:
        raise ValueError("binary targets must be 0 or 1")
    return true_positive, predicted_count, actual_count


@PublicAPI(stability="alpha")
def binary_precision(
    logits: torch.Tensor, targets: torch.Tensor
) -> TorchMetricContribution:
    """Return true positives and predicted positives for sum_count reduction.

    Supply matching (rows,) or (rows, 1) tensors of finite floating-point
    logits and labels of 0 or 1. A nonnegative logit predicts class 1.
    A batch with no predicted positives contributes (0, 0).
    """
    true_positive, predicted, _ = _binary_positive_counts(logits, targets)
    return TorchMetricContribution(true_positive, predicted)


@PublicAPI(stability="alpha")
def binary_recall(
    logits: torch.Tensor, targets: torch.Tensor
) -> TorchMetricContribution:
    """Return true positives and actual positives for sum_count reduction.

    Inputs and the decision boundary follow `binary_precision`. A batch
    with no positive labels contributes (0, 0).
    """
    true_positive, _, positive = _binary_positive_counts(logits, targets)
    return TorchMetricContribution(true_positive, positive)


@PublicAPI(stability="alpha")
def binary_f1(logits: torch.Tensor, targets: torch.Tensor) -> TorchMetricContribution:
    """Return twice the true positives and the sum of predicted and actual positives.

    Inputs and the decision boundary follow `binary_precision`. Reduce with
    sum_count. A batch with no predicted or actual positives contributes (0, 0).
    """
    true_positive, predicted, positive = _binary_positive_counts(logits, targets)
    return TorchMetricContribution(2 * true_positive, predicted + positive)


def _row_vector(values: torch.Tensor, name: str) -> torch.Tensor:
    if values.ndim == 2 and values.shape[1] == 1:
        return values.squeeze(1)
    if values.ndim != 1:
        raise ValueError(f"{name} must have shape (rows,) or (rows, 1)")
    return values


def _class_indices(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    import torch

    if logits.ndim != 2 or logits.shape[1] < 2 or not logits.is_floating_point():
        raise ValueError(
            "multiclass logits must be floating point with shape (rows, classes) "
            "and at least two classes"
        )
    targets = _row_vector(targets, "multiclass targets")
    if targets.shape[0] != logits.shape[0]:
        raise ValueError("multiclass logits and targets must have equal row counts")
    if (
        targets.is_floating_point()
        or targets.is_complex()
        or targets.dtype == torch.bool
    ):
        raise ValueError("multiclass targets must be integer class indices")
    indices = targets.long()
    # Reject PyTorch's default ignore_index (-100) as well as other invalid labels.
    if ((indices < 0) | (indices >= logits.shape[1])).any():
        raise ValueError("class indices must be in [0, classes)")
    return indices


@PublicAPI(stability="alpha")
def multiclass_cross_entropy_loss(
    logits: torch.Tensor, targets: torch.Tensor
) -> TorchLossContribution:
    """Return the differentiable sum of unweighted cross-entropies and row count.

    Supply floating-point logits of shape (rows, classes) with at least two
    classes. Targets of shape (rows,) or (rows, 1) must be zero-based integer
    class indices. All rows count and no label is ignored. Cross-entropy and
    its sum use at least float32 precision, preserving float64 logits.
    """
    import torch

    indices = _class_indices(logits, targets)
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    numerator = torch.nn.functional.cross_entropy(logits, indices, reduction="sum")
    return TorchLossContribution(numerator, logits.shape[0])


@PublicAPI(stability="alpha")
def multiclass_accuracy(
    logits: torch.Tensor, targets: torch.Tensor
) -> TorchMetricContribution:
    """Return the number of correct top-1 predictions and row count.

    Inputs follow `multiclass_cross_entropy_loss`. Ties select the first
    class with the maximum logit.
    """
    indices = _class_indices(logits, targets)
    correct = logits.argmax(dim=1).eq(indices)
    return TorchMetricContribution(correct.sum().item(), logits.shape[0])


def _regression_inputs(
    predictions: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    predictions = _row_vector(predictions, "regression predictions")
    targets = _row_vector(targets, "regression targets")
    if predictions.shape != targets.shape:
        raise ValueError(
            "regression predictions and targets must have equal row counts"
        )
    if not predictions.is_floating_point():
        raise ValueError("regression predictions must be floating point")
    if targets.is_complex() or targets.dtype == torch.bool:
        raise ValueError("regression targets must be floating point or integer")
    # Promote before computing errors: both squaring and summing can overflow FP16.
    dtype = torch.promote_types(predictions.dtype, torch.float32)
    if targets.is_floating_point():
        dtype = torch.promote_types(dtype, targets.dtype)
    return predictions.to(dtype), targets.to(dtype)


@PublicAPI(stability="alpha")
def mean_squared_error_loss(
    predictions: torch.Tensor, targets: torch.Tensor
) -> TorchLossContribution:
    """Return the differentiable sum of squared errors and row count.

    Supply one floating-point prediction and one floating-point or integer
    target per row. Each tensor may have shape (rows,) or (rows, 1).
    Errors and sums use at least float32 precision, preserving float64
    if either input uses it.
    """
    import torch

    predictions, targets = _regression_inputs(predictions, targets)
    numerator = torch.nn.functional.mse_loss(predictions, targets, reduction="sum")
    return TorchLossContribution(numerator, predictions.shape[0])


@PublicAPI(stability="alpha")
def mean_absolute_error_loss(
    predictions: torch.Tensor, targets: torch.Tensor
) -> TorchLossContribution:
    """Return the differentiable L1 sum and row count for single-target MAE.

    Inputs follow `mean_squared_error_loss`. Use `mean_absolute_error` for
    a metric without gradients.
    """
    import torch

    predictions, targets = _regression_inputs(predictions, targets)
    numerator = torch.nn.functional.l1_loss(predictions, targets, reduction="sum")
    return TorchLossContribution(numerator, predictions.shape[0])


@PublicAPI(stability="alpha")
def huber_loss(
    predictions: torch.Tensor, targets: torch.Tensor, *, delta: float = 1.0
) -> TorchLossContribution:
    """Return the differentiable Huber loss sum and row count for one target.

    Inputs follow `mean_squared_error_loss`. The finite, positive delta sets
    the absolute error at which the loss changes from quadratic to linear.
    """
    import torch

    if (
        isinstance(delta, bool)
        or not isinstance(delta, (int, float))
        or not math.isfinite(delta)
        or delta <= 0
    ):
        raise ValueError("Huber delta must be finite and positive")
    predictions, targets = _regression_inputs(predictions, targets)
    numerator = torch.nn.functional.huber_loss(
        predictions, targets, reduction="sum", delta=delta
    )
    return TorchLossContribution(numerator, predictions.shape[0])


@PublicAPI(stability="alpha")
def mean_absolute_error(
    predictions: torch.Tensor, targets: torch.Tensor
) -> TorchMetricContribution:
    """Return the absolute error sum and row count for single-target MAE.

    Inputs follow `mean_squared_error_loss`. The metric does not track gradients.
    """
    import torch

    with torch.no_grad():
        predictions, targets = _regression_inputs(predictions, targets)
        total = torch.nn.functional.l1_loss(predictions, targets, reduction="sum")
    return TorchMetricContribution(total.item(), predictions.shape[0])


@PublicAPI(stability="alpha")
def mean_squared_error(
    predictions: torch.Tensor, targets: torch.Tensor
) -> TorchMetricContribution:
    """Return the squared error sum and row count for single-target MSE.

    Inputs follow `mean_squared_error_loss`. The metric does not track gradients.
    """
    import torch

    with torch.no_grad():
        predictions, targets = _regression_inputs(predictions, targets)
        total = torch.nn.functional.mse_loss(predictions, targets, reduction="sum")
    return TorchMetricContribution(total.item(), predictions.shape[0])


def _threshold_counts(
    logits: torch.Tensor, targets: torch.Tensor, thresholds: tuple[float, ...]
) -> tuple[float, ...]:
    import torch

    _check_binary_shapes(logits, targets)
    if (
        not logits.is_floating_point()
        or targets.is_complex()
        or not logits.isfinite().all()
        or not ((targets == 0) | (targets == 1)).all()
    ):
        raise ValueError("ROC-AUC requires finite logits and binary labels")
    # One histogram per label avoids allocating a rows-by-thresholds matrix.
    boundaries = torch.tensor(thresholds, device=logits.device, dtype=torch.float64)
    bins = torch.bucketize(logits.flatten().double().sigmoid(), boundaries, right=True)
    width = len(thresholds) + 1
    counts = torch.bincount(
        bins + targets.flatten().long() * width, minlength=2 * width
    ).reshape(2, width)
    cumulative = counts.cumsum(dim=1)
    tn, fn = cumulative[:, :-1]
    fp, tp = cumulative[:, -1:] - cumulative[:, :-1]
    return tuple(torch.stack((tn, fp, fn, tp), dim=1).flatten().tolist())


@PublicAPI(stability="alpha")
def metric_states(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    specs: Mapping[str, TorchMetricSpec],
) -> dict[str, TorchMetricState]:
    """Build detached batch states for a single output of a TorchRecipe.

    Pass raw logits for classification and paired row values for regression.
    Use matching specs on every worker, including on zero-row batches.
    The returned mapping belongs in TorchStepResult.metric_states.
    """
    import torch

    result: dict[str, TorchMetricState] = {}
    class_counts: tuple[float, ...] | None = None
    regression: tuple[float, ...] | None = None
    with torch.no_grad():
        for name, spec in specs.items():
            if spec.num_classes is not None:
                if predictions.ndim != 2 or predictions.shape[1] != spec.num_classes:
                    raise ValueError("logit width must match num_classes")
                if class_counts is None:
                    indices = _class_indices(predictions, targets)
                    if not predictions.isfinite().all():
                        raise ValueError("classification logits must be finite")
                    selected = predictions.argmax(dim=1)
                    class_counts = tuple(
                        torch.stack(
                            [
                                torch.bincount(items, minlength=spec.num_classes)
                                for items in (
                                    indices[selected == indices],
                                    selected,
                                    indices,
                                )
                            ],
                            dim=1,
                        )
                        .flatten()
                        .tolist()
                    )
                values = class_counts
            elif spec.kind == "roc_auc":
                values = _threshold_counts(predictions, targets, spec.thresholds)
            else:
                if regression is None:
                    if not predictions.is_floating_point():
                        raise ValueError(
                            "regression predictions must be floating point"
                        )
                    predicted, actual = _regression_inputs(
                        predictions.double(), targets
                    )
                    n = actual.numel()
                    if n:
                        variance, mean = torch.var_mean(actual, correction=0)
                        error = (predicted - actual).square().sum()
                        regression = (
                            n,
                            *torch.stack((error, mean, variance * n)).tolist(),
                        )
                    else:
                        regression = (0, 0, 0, 0)
                values = regression if spec.kind == "r2" else regression[:2]
            result[name] = TorchMetricState(spec, values)
    return result
