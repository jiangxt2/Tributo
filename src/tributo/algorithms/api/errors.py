"""Portable algorithm execution errors."""

from __future__ import annotations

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
