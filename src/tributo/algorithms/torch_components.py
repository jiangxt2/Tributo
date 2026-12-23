"""Optional components for PyTorch algorithms that implement TorchRecipe."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from tributo.algorithms.api.torch_runtime import (
    TorchLossContribution,
    TorchMetricContribution,
)
from tributo.algorithms.spi.torch import TorchBatch, TorchBatchContext
from tributo.util.annotations import PublicAPI

if TYPE_CHECKING:
    import torch

__all__ = ["binary_accuracy", "binary_cross_entropy_loss", "dense_column_batch"]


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
