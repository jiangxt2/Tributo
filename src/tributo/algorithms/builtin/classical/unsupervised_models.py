"""Typed model metadata for official unsupervised algorithms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KMeansModel:
    """Cluster-center state produced by distributed KMeans fitting."""

    centers: np.ndarray
    feature_names: tuple[str, ...]
    n_iter: int
    variant: str

    def __post_init__(self) -> None:
        centers = np.asarray(self.centers, dtype=np.float64)
        if centers.ndim != 2 or not centers.shape[0] or not centers.shape[1]:
            raise ValueError("KMeans centers must be a non-empty matrix")
        if len(self.feature_names) != centers.shape[1]:
            raise ValueError("KMeans centers and feature names disagree")
        if self.n_iter < 1 or self.variant not in {"kmeans", "minibatch"}:
            raise ValueError("KMeans metadata is invalid")
        object.__setattr__(self, "centers", centers)
        object.__setattr__(self, "feature_names", tuple(self.feature_names))


__all__ = ["KMeansModel"]
