"""Bounded statistics for opt-in TorchRecipe metrics."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import batched, pairwise
from typing import Any, Literal

from tributo._common.immutable import FrozenDict
from tributo.algorithms.api.errors import AlgorithmConfigurationError
from tributo.util.annotations import PublicAPI


@PublicAPI(stability="alpha")
@dataclass(frozen=True)
class TorchMetricSpec:
    """Declare one global score, independently of its report name.

    For precision, recall and F1, supply num_classes and either a zero-based
    class index or a macro/weighted average. For approximate binary ROC-AUC,
    supply an increasing sequence of probability thresholds.
    """

    kind: Literal["rmse", "r2", "precision", "recall", "f1", "roc_auc"]
    num_classes: int | None = None
    average: Literal["macro", "weighted"] | int | None = None
    thresholds: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.kind in ("precision", "recall", "f1"):
            if (
                type(self.num_classes) is not int
                or not 2 <= self.num_classes <= 256
                or not (
                    self.average in ("macro", "weighted")
                    or (
                        type(self.average) is int
                        and 0 <= self.average < self.num_classes
                    )
                )
            ):
                raise AlgorithmConfigurationError(
                    "Expected 2 to 256 classes and a valid average or class index"
                )
        elif (
            self.kind not in ("rmse", "r2", "roc_auc")
            or self.num_classes is not None
            or self.average is not None
        ):
            raise AlgorithmConfigurationError(
                "Invalid Torch metric kind or class options"
            )
        if not isinstance(self.thresholds, (list, tuple)):
            raise AlgorithmConfigurationError(
                "Torch metric thresholds must be a sequence"
            )
        if self.kind == "roc_auc":
            if (
                not 1 <= len(self.thresholds) <= 256
                or any(
                    type(t) not in (int, float) or not 0 <= t <= 1
                    for t in self.thresholds
                )
                or any(a >= b for a, b in zip(self.thresholds, self.thresholds[1:]))
            ):
                raise AlgorithmConfigurationError(
                    "Expected 1 to 256 increasing ROC thresholds in [0, 1]"
                )
        elif self.thresholds:
            raise AlgorithmConfigurationError("Only ROC-AUC accepts thresholds")
        object.__setattr__(self, "thresholds", tuple(float(t) for t in self.thresholds))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible declaration for the worker policy."""
        result: dict[str, Any] = {"kind": self.kind}
        if self.num_classes is not None:
            result.update(num_classes=self.num_classes, average=self.average)
        if self.thresholds:
            result["thresholds"] = list(self.thresholds)
        return result


@PublicAPI(stability="alpha")
@dataclass(frozen=True)
class TorchMetricState:
    """Detached batch statistics returned by torch_components.metric_states."""

    spec: TorchMetricSpec
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.spec, TorchMetricSpec):
            raise AlgorithmConfigurationError("Expected a TorchMetricSpec")
        if self.spec.num_classes is not None:
            width = 3 * self.spec.num_classes
        elif self.spec.thresholds:
            width = 4 * len(self.spec.thresholds)
        else:
            width = 4 if self.spec.kind == "r2" else 2
        if (
            not isinstance(self.values, tuple)
            or len(self.values) != width
            or any(
                type(v) not in (int, float) or not math.isfinite(v) for v in self.values
            )
        ):
            raise AlgorithmConfigurationError(
                "Invalid Torch metric state size or non-finite value"
            )
        if any(
            v < 0
            for i, v in enumerate(self.values)
            if not (self.spec.kind == "r2" and i == 2)
        ):
            raise AlgorithmConfigurationError(
                "Torch metric counts and squared errors must be non-negative"
            )
        if self.spec.kind in ("rmse", "r2"):
            n = self.values[0]
            if n % 1 or (not n and any(self.values)):
                raise AlgorithmConfigurationError(
                    "Invalid regression sample count or empty state"
                )
        elif any(value % 1 for value in self.values):
            raise AlgorithmConfigurationError("Classification counts must be integers")
        elif self.spec.num_classes is not None:
            tp, predicted, actual = (self.values[i::3] for i in range(3))
            if sum(predicted) != sum(actual) or any(
                t > min(p, a) for t, p, a in zip(tp, predicted, actual, strict=True)
            ):
                raise AlgorithmConfigurationError("Inconsistent multiclass counts")
        elif self.spec.kind == "roc_auc":
            for lower, higher in pairwise(batched(self.values, 4)):
                low_tn, low_fp, low_fn, low_tp = lower
                high_tn, high_fp, high_fn, high_tp = higher
                if (
                    low_tn + low_fp != high_tn + high_fp
                    or low_fn + low_tp != high_fn + high_tp
                ):
                    raise AlgorithmConfigurationError(
                        "ROC-AUC class totals must be constant across thresholds"
                    )
                if high_tp > low_tp or high_fp > low_fp:
                    raise AlgorithmConfigurationError(
                        "ROC-AUC true and false positives cannot increase at higher thresholds"
                    )


@dataclass(frozen=True, eq=False)
class _MetricSpecs(Mapping[str, TorchMetricSpec]):
    """Keep immutable specs picklable without changing FrozenDict's JSON contract."""

    entries: tuple[tuple[str, TorchMetricSpec], ...]

    def __getitem__(self, key: str) -> TorchMetricSpec:
        for name, spec in self.entries:
            if key == name:
                return spec
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (key for key, _ in self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __hash__(self) -> int:
        return hash(self.entries)


def _is_checkpoint_reserved_key(name: str) -> bool:
    """Check the same metadata keys at declaration and checkpoint reporting."""
    key = name.casefold()
    return key in {
        "path",
        "uri",
        "locator",
        "checkpoint",
        "credential",
        "credentials",
        "secret",
        "secrets",
        "password",
        "token",
    } or key.endswith(("_path", "_uri", "_locator"))


def _metric_specs(
    specs: Mapping[str, TorchMetricSpec], reducers: Mapping[str, object]
) -> Mapping[str, TorchMetricSpec]:
    """Keep new output names disjoint from legacy metrics and split aliases."""
    if not isinstance(specs, Mapping):
        raise AlgorithmConfigurationError(
            "Expected a mapping of Torch metric specifications"
        )
    if specs:
        occupied = set(reducers) | {"loss", "train_loss", "training_iteration"}
        for name, spec in specs.items():
            if (
                not isinstance(name, str)
                or not name
                or name.startswith(("val_", "test_", "_"))
                or _is_checkpoint_reserved_key(name)
                or not isinstance(spec, TorchMetricSpec)
                or {name, "val_" + name, "test_" + name} & occupied
            ):
                raise AlgorithmConfigurationError(
                    f"Invalid or conflicting Torch metric declaration: {name!r}"
                )
    return _MetricSpecs(tuple(sorted(specs.items()))) if specs else FrozenDict()
