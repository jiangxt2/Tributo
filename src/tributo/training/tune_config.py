"""Ray Tune hyperparameter search configuration.

TuneSearchConfig controls the search process behavior (algorithm, scheduler, sampling count, etc.),
which is separate from the training configuration (hyperparameters themselves).

Naming note: uses TuneSearchConfig instead of TuneConfig to avoid
naming conflicts with Ray's ray.tune.TuneConfig.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from tributo.util.annotations import PublicAPI

if TYPE_CHECKING:
    from ray.tune.schedulers import TrialScheduler

    from tributo.algorithms.api import DistributedAlgorithmDescriptor


@PublicAPI(stability="beta")
class TuneSearchConfig(BaseModel):
    """Ray Tune hyperparameter search configuration.

    Controls the search process behavior (algorithm, scheduler, sampling count, etc.),
    which is separate from the training configuration (hyperparameters themselves).

    Attributes:
        metric: Name of the optimization target metric.
        mode: Optimization direction, "min" or "max".
        num_samples: Number of samples (repeated experiments per config).
        max_concurrent_trials: Maximum concurrent trials, None means unlimited.
        time_budget_s: Global time budget in seconds, None means unlimited.
        search_alg: Search algorithm, supports "random" and "bayesopt".
        scheduler: Scheduler, supports "fifo", "asha" and "hyperband".
        progress_attr: Reported training progress used by portable Tune trials.
        scheduler_max_t: Maximum progress for portable Tune's ASHA scheduler.
        fail_fast: Whether to abort the experiment immediately on first trial failure.
    """

    model_config = ConfigDict(extra="forbid")

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: str) -> str:
        """Validate mode is 'min' or 'max'."""
        if v not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got '{v}'")
        return v

    @field_validator("search_alg")
    @classmethod
    def validate_search_alg(cls, v: str) -> str:
        """Validate search algorithm name."""
        supported = ("random", "bayesopt")
        if v not in supported:
            raise ValueError(f"search_alg must be one of {supported}, got '{v}'")
        return v

    @field_validator("scheduler")
    @classmethod
    def validate_scheduler(cls, v: str) -> str:
        """Validate scheduler name."""
        supported = ("fifo", "asha", "hyperband")
        if v not in supported:
            raise ValueError(f"scheduler must be one of {supported}, got '{v}'")
        return v

    metric: str = Field(
        default="loss",
        description="Optimization target metric",
    )
    mode: str = Field(
        default="min",
        description="Optimization direction: min or max",
    )
    num_samples: int = Field(
        default=1,
        ge=1,
        description="Number of samples",
    )
    max_concurrent_trials: int | None = Field(
        default=None,
        ge=1,
        description="Maximum number of concurrent trials",
    )
    time_budget_s: float | None = Field(
        default=None,
        gt=0,
        description="Global time budget in seconds",
    )
    search_alg: str = Field(
        default="random",
        description="Search algorithm: random / bayesopt",
    )
    scheduler: str = Field(
        default="fifo",
        description="Scheduler: fifo / asha / hyperband",
    )
    progress_attr: str | None = Field(default=None, min_length=1)
    scheduler_max_t: int | None = Field(default=None, ge=1)
    fail_fast: bool = Field(
        default=False,
        description="Abort immediately on first trial failure",
    )


def build_portable_scheduler(
    config: TuneSearchConfig,
    descriptor: DistributedAlgorithmDescriptor,
    effective_config: Mapping[str, Any],
    search_paths: frozenset[str],
) -> TrialScheduler:
    """Build a scheduler only when the objective is available at its required cadence."""
    from ray.tune.schedulers import ASHAScheduler

    from tributo.algorithms.api import (
        DistributionStrategy,
        FrameworkNativePolicy,
        IterativeOptimizationPolicy,
    )
    from tributo.exceptions import JobConfigurationError
    from tributo.training._tune_common import _SCHEDULER_MAP

    if config.scheduler != "asha":
        if config.scheduler_max_t is not None:
            raise JobConfigurationError("scheduler_max_t requires ASHA")
        return _SCHEDULER_MAP[config.scheduler]()
    if config.progress_attr is None:
        raise JobConfigurationError("ASHA requires a progress attribute")

    distribution = descriptor.registration.distribution_spec
    strategy = distribution.strategy if distribution is not None else None
    policy = distribution.policy if distribution is not None else None
    training = effective_config.get("training", {})
    if not isinstance(training, Mapping):
        raise JobConfigurationError("training must be a mapping")
    relevant_paths: tuple[str, ...] = ()
    steps: object = None
    first_report: object = 1
    if (
        isinstance(policy, FrameworkNativePolicy)
        and policy.framework == "xgboost-rabit"
    ):
        if config.progress_attr == "training_rounds" and config.metric.startswith(
            ("train-", "validation-")
        ):
            steps = training.get("num_rounds", 10)
            first_report = training.get("checkpoint_interval_rounds", 0)
            relevant_paths = (
                "training.num_rounds",
                "training.checkpoint_interval_rounds",
                "training.early_stopping_rounds",
                "model.eval_metric",
            )
            patience = training.get("early_stopping_rounds")
            if (
                patience is not None
                and isinstance(first_report, int)
                and (not isinstance(patience, int) or first_report > patience)
            ):
                first_report = 0
    elif (
        strategy is DistributionStrategy.RAY_TRAIN_TORCH
        and config.metric == "train_loss"
    ):
        if descriptor.name in {"dnn", "pu"}:
            steps = training.get("epochs", 1)
            relevant_paths = ("training.epochs",)
    elif isinstance(policy, IterativeOptimizationPolicy):
        if (descriptor.name, config.metric) in {
            ("kmeans", "inertia"),
            ("linear_regression", "loss"),
            ("logistic_regression", "loss"),
        }:
            steps = policy.max_rounds

    if any(
        path == key or path.startswith(key + ".") or key.startswith(path + ".")
        for path in search_paths
        for key in relevant_paths
    ):
        raise JobConfigurationError(
            "ASHA search cannot vary settings that control reporting"
        )
    if (
        type(first_report) is not int
        or type(steps) is not int
        or not 0 < first_report < steps
    ):
        raise JobConfigurationError(
            "ASHA requires the selected objective before training completes; use FIFO"
        )
    return ASHAScheduler(
        time_attr=config.progress_attr,
        max_t=config.scheduler_max_t or steps,
        stop_last_trials=False,
    )
