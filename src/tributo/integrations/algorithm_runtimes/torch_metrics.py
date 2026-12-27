"""Merge bounded TorchRecipe statistics before reporting a scalar per metric."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from tributo.algorithms.api import AlgorithmExecutionError, TorchMetricState
from tributo.algorithms.builtin._evaluation.classification import (
    _averages,
    _roc_curve,
    _scores,
)
from tributo.algorithms.builtin._evaluation.regression import _r2_score

if TYPE_CHECKING:
    import torch


def _combine_r2(left: tuple[float, ...], right: tuple[float, ...]) -> tuple[float, ...]:
    """Merge centered sums of squares including the between-shard variation."""
    n, error, mean, m2 = left
    k, other_error, other_mean, other_m2 = right
    if not n:
        return right
    if not k:
        return left
    delta = other_mean - mean
    fraction = k / (n + k)
    return (
        n + k,
        error + other_error,
        mean + delta * fraction,
        m2 + other_m2 + delta * delta * n * fraction,
    )


def accumulate_states(
    totals: dict[str, TorchMetricState],
    states: Mapping[str, TorchMetricState],
    *,
    prefix: str = "",
) -> None:
    for key, state in states.items():
        name = prefix + key
        previous = totals.get(name)
        if previous is None:
            totals[name] = state
            continue
        if state.spec != previous.spec:
            raise AlgorithmExecutionError(
                f"Torch metric {name!r} changed specification"
            )
        if state.spec.kind == "r2":
            values = _combine_r2(previous.values, state.values)
        else:
            values = tuple(
                a + b for a, b in zip(previous.values, state.values, strict=True)
            )
        totals[name] = TorchMetricState(state.spec, values)


def _global_state(
    state: TorchMetricState, device: torch.device, dist: Any, world_size: int
) -> TorchMetricState:
    import torch

    if not dist.is_available() or not dist.is_initialized():
        if world_size != 1:
            raise AlgorithmExecutionError(
                "Distributed Torch metrics require a process group"
            )
        return state
    tensor = torch.tensor(state.values, dtype=torch.float64, device=device)
    if state.spec.kind == "r2":
        # Four scalars per worker. M2 cannot be summed without the shard means.
        shards = [torch.empty_like(tensor) for _ in range(world_size)]
        dist.all_gather(shards, tensor)
        values: tuple[float, ...] = (0, 0, 0, 0)
        for shard in shards:
            values = _combine_r2(values, tuple(shard.tolist()))
    else:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        values = tuple(tensor.tolist())
    return TorchMetricState(state.spec, values)


def _score(state: TorchMetricState) -> float | None:
    spec, values = state.spec, state.values
    if spec.kind == "rmse":
        count, error = values
        return math.sqrt(error / count) if count else None
    if spec.kind == "r2":
        count, error, _, variation = values
        return _r2_score(int(count), error, variation)
    if spec.kind == "roc_auc":
        counts = [[int(x) for x in values[i : i + 4]] for i in range(0, len(values), 4)]
        auc: float | None = _roc_curve(spec.thresholds, counts)["auc"]
        return auc
    rows = []
    for i in range(0, len(values), 3):
        tp, predicted, actual = map(int, values[i : i + 3])
        rows.append(_scores(tp, predicted - tp, actual - tp, actual))
    count = sum(row["support"] for row in rows)
    if not count:
        return None
    result: float | None
    if isinstance(spec.average, int):
        result = rows[spec.average][spec.kind]
    else:
        result = _averages(rows, count)[spec.kind][spec.average]
    return result


def reduce_states(
    totals: Mapping[str, TorchMetricState],
    *,
    device: torch.device,
    dist: Any,
    world_size: int,
    periodic: bool = False,
) -> dict[str, float]:
    """Reduce matching contributions on every rank without mutating local totals."""
    metrics = {}
    for name in sorted(totals):
        state = _global_state(totals[name], device, dist, world_size)
        value = _score(state)
        if value is None:
            if periodic:
                continue
            raise AlgorithmExecutionError(
                f"Torch metric {name!r} is undefined over the full dataset"
            )
        if not math.isfinite(value):
            raise AlgorithmExecutionError(f"Torch metric {name!r} is not finite")
        metrics[name] = value
    return metrics
