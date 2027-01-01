"""Prepare a single context with the upstream CPU estimator."""

from __future__ import annotations

import hashlib
import os
import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np

from tributo.algorithms import JoblibEstimatorRecipe
from tributo.algorithms.api import AlgorithmConfigurationError, AlgorithmInputError
from tributo.algorithms.api.errors import ContextLimitError
from tributo.algorithms.spi import MaterializedTabularInputView

from .descriptor import CACHE_FEATURES, CACHE_ROWS, MAX_FEATURES, MAX_ROWS

CHECKPOINTS = {
    "classification": (
        "tabicl-classifier-v2-20260212.ckpt",
        110368038,
        "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
    ),
    "regression": (
        "tabicl-regressor-v2-20260212.ckpt",
        114324594,
        "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a",
    ),
}


def checkpoint(task: str) -> Path:
    """Resolve only an operator-provisioned checkpoint, never a Hub fallback."""
    name, size, digest = CHECKPOINTS[task]
    root = os.environ.get("TRIBUTO_TABICL_DIR")
    if not root or not Path(root).is_absolute():
        raise AlgorithmConfigurationError(
            "Set TRIBUTO_TABICL_DIR to an absolute checkpoint directory"
        )
    path = Path(root) / name
    if not path.is_file() or path.stat().st_size != size:
        raise AlgorithmConfigurationError(
            f"Provision {name} ({size} bytes) in TRIBUTO_TABICL_DIR"
        )
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise AlgorithmConfigurationError(f"Checkpoint SHA-256 mismatch for {name}")
    return path


def versions() -> dict[str, str]:
    packages = {
        key: version(key)
        for key in ("tabicl", "torch", "numpy", "scikit-learn", "scipy")
    }
    if packages["tabicl"] != "2.2.1":
        raise AlgorithmConfigurationError("Install tributo[tabicl] with tabicl==2.2.1")
    return packages


@dataclass(frozen=True)
class Context:
    metadata: dict[str, Any]
    state: bytes


class ContextCodec:
    """Account the fitted pickle without loading it on the driver."""

    def dumps(self, value: object) -> bytes:
        if not isinstance(value, Context):
            raise TypeError("TabICL context required")
        return value.state


@dataclass
class _TabICLFit:
    """Carry only configuration across the coordinator-to-fit task boundary."""

    task: str
    kv_cache: bool
    n_estimators: int
    random_state: int
    n_jobs: int = 1

    def set_params(self, *, n_jobs: int) -> _TabICLFit:
        self.n_jobs = n_jobs
        return self

    def fit(self, x: np.ndarray, y: np.ndarray) -> object:
        from tabicl import TabICLClassifier, TabICLRegressor

        # The coordinator and the fit worker can have different local mounts.
        path = checkpoint(self.task)
        estimator = TabICLRegressor if self.task == "regression" else TabICLClassifier
        return estimator(
            model_path=str(path),
            checkpoint_version=path.name,
            allow_auto_download=False,
            device="cpu",
            n_jobs=self.n_jobs,
            kv_cache=self.kv_cache,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        ).fit(x, y)


class TabICLRecipe(JoblibEstimatorRecipe):
    def build_estimator(self, config: Mapping[str, Any]) -> _TabICLFit:
        self.task = config.get("task", "classification")
        return _TabICLFit(
            task=self.task,
            kv_cache=config.get("kv_cache", False),
            n_estimators=config.get("n_estimators", 2),
            random_state=config.get("random_state", 42),
        )

    def fit_arguments(
        self, inputs: Mapping[str, object], config: Mapping[str, Any]
    ) -> tuple[tuple[object, ...], Mapping[str, object]]:
        view = cast(MaterializedTabularInputView, inputs["train"])
        self.features = view.feature_names
        self.rows = view.row_count
        max_features = CACHE_FEATURES if config.get("kv_cache") else MAX_FEATURES
        max_rows = CACHE_ROWS if config.get("kv_cache") else MAX_ROWS
        limit = min(config.get("max_context_rows", max_rows), max_rows)
        if not self.rows or not self.features:
            raise AlgorithmInputError("TabICL requires a non-empty labeled context")
        if self.rows > limit:
            raise ContextLimitError("rows", limit)
        if len(self.features) > max_features:
            raise ContextLimitError("features", max_features)
        if not view.label_name or view.label_name in self.features:
            raise AlgorithmInputError("TabICL requires one separate label")
        columns = view.columns()
        x = np.column_stack([np.asarray(columns[name]) for name in self.features])
        y = np.asarray(columns[view.label_name])
        if x.dtype.kind not in "iuf" or y.dtype.kind not in "iuf" or y.ndim != 1:
            raise AlgorithmInputError(
                "TabICL requires numeric features and a single numeric target"
            )
        x = x.astype(np.float32)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise AlgorithmInputError("TabICL requires finite values")
        if self.task == "classification":
            class_count = np.unique(y).size
            if (
                y.dtype.kind not in "iu"
                or not np.can_cast(y.dtype, np.int64)
                or class_count < 2
            ):
                raise AlgorithmInputError(
                    "TabICL requires at least two integer classes representable as int64"
                )
            if config.get("kv_cache") and class_count > 10:
                raise ContextLimitError("classes", 10)
        return (x, y), {}

    def parallelism_contract(self) -> Mapping[str, object]:
        return {"fit_operations": ("fit",), "exactness": "exact"}

    def extract_model(self, fitted_estimator: object) -> Context:
        estimator = cast(Any, fitted_estimator)
        metadata = {
            "task": self.task,
            "features": list(self.features),
            "rows": self.rows,
            "classes": estimator.classes_.tolist()
            if self.task == "classification"
            else [],
            "versions": versions(),
            "checkpoint": list(CHECKPOINTS[self.task]),
            "path": estimator.model_path,
            "kv_cache": estimator.kv_cache,
            "random_state": estimator.random_state,
            "n_estimators": estimator.n_estimators,
        }
        # Upstream __getstate__ keeps the context and optional cache, omitting weights.
        return Context(metadata, pickle.dumps(estimator, protocol=5))

    def model_codec(self) -> ContextCodec:
        return ContextCodec()
