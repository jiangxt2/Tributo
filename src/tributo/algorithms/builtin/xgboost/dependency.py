"""Validate the mutually exclusive XGBoost distributions before import."""

import importlib.metadata

from tributo.algorithms import validate_worker_environment
from tributo.algorithms.api import AlgorithmDependencyError, EnvironmentSpec


def validate_xgboost(expected: dict[str, str] | None = None) -> dict[str, str]:
    try:
        versions = validate_worker_environment(
            EnvironmentSpec(
                environment_id="tributo.official.xgboost.dependency.v1",
                dependency_alternatives=(("xgboost>=2.1,<4", "xgboost-cpu>=2.1,<4"),),
            )
        )
        versions.pop("python", None)
        versions["tributo"] = importlib.metadata.version("tributo")
        if expected is not None and versions != expected:
            raise AlgorithmDependencyError(
                f"XGBoost worker environment {versions} differs from driver {expected}"
            )
        return versions
    except AlgorithmDependencyError as exc:
        raise AlgorithmDependencyError(
            f"{exc}; install exactly one of tributo[xgboost] or tributo[xgboost-cpu]"
        ) from exc
