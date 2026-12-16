"""Feature engineering module.

Provides feature column type definitions, preprocessing pipelines and PyTorch Dataset adapters.
"""

from __future__ import annotations

from tributo.training.features.column_types import DenseFeat, SparseFeat
from tributo.training.features.fitted import (
    CategoricalFeature,
    FittedPreprocessing,
    NumericFeature,
    PreprocessingSpec,
    apply_preprocessing,
    fit_and_apply_roles,
    fit_preprocessing,
)
from tributo.training.features.ray_preprocessing import (
    RayPreprocessingSpec,
    RayPreprocessorState,
    RayPreprocessorStep,
)

__all__ = [
    "SparseFeat",
    "DenseFeat",
    "CategoricalFeature",
    "FittedPreprocessing",
    "NumericFeature",
    "PreprocessingSpec",
    "RayPreprocessingSpec",
    "RayPreprocessorState",
    "RayPreprocessorStep",
    "apply_preprocessing",
    "fit_and_apply_roles",
    "fit_preprocessing",
]
