"""Portable algorithm execution errors."""

from __future__ import annotations

from typing import Literal

from tributo.exceptions import (
    DataSourceError,
    JobConfigurationError,
    JobExecutionError,
)
from tributo.util.annotations import PublicAPI


@PublicAPI(stability="alpha")
class AlgorithmConfigurationError(JobConfigurationError):
    """An algorithm declaration or request is invalid."""


class EmptyTrainingInputError(AlgorithmConfigurationError):
    """The prepared training input was read successfully and has zero rows."""


@PublicAPI(stability="alpha")
class AlgorithmResolutionError(JobConfigurationError):
    """A request could not be resolved to one implementation."""


@PublicAPI(stability="alpha")
class AlgorithmInputError(DataSourceError):
    """An algorithm input binding or runtime input is invalid."""


class EstimatorInputError(AlgorithmInputError):
    """A bounded input diagnostic containing only fixed text and counts."""


class ContextLimitError(AlgorithmInputError):
    """Only a dimension and a positive integer cross the Ray error boundary."""

    def __init__(self, dimension: Literal["rows", "features", "classes"], limit: int):
        if (
            dimension not in ("rows", "features", "classes")
            or type(limit) is not int
            or limit < 1
        ):
            raise ValueError("Invalid context limit")
        super().__init__(dimension, limit)

    def __str__(self) -> str:
        dimension, limit = self.args
        if dimension == "classes":
            return f"Disable kv_cache for more than {limit} classes."
        if dimension == "features":
            return f"Reduce the context to at most {limit} features."
        return f"Context exceeds {limit} rows. Supply a smaller labeled sample."


@PublicAPI(stability="alpha")
class AlgorithmDependencyError(JobExecutionError):
    """A Worker environment does not satisfy declared dependencies."""


@PublicAPI(stability="alpha")
class AlgorithmExecutionError(JobExecutionError):
    """A portable algorithm implementation failed during execution."""


__all__ = [
    "AlgorithmConfigurationError",
    "AlgorithmDependencyError",
    "AlgorithmExecutionError",
    "AlgorithmInputError",
    "AlgorithmResolutionError",
]
