"""Ray Tune hyperparameter search configuration.

TuneSearchConfig controls the search process behavior (algorithm, scheduler, sampling count, etc.),
which is separate from the training configuration (hyperparameters themselves).

Naming note: uses TuneSearchConfig instead of TuneConfig to avoid
naming conflicts with Ray's ray.tune.TuneConfig.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from tributo._common.ray_options import native_options
from tributo.util.annotations import PublicAPI

if TYPE_CHECKING:
    from ray.tune.schedulers import TrialScheduler

    from tributo.algorithms.api import DistributedAlgorithmDescriptor, ExecutionRequest


@PublicAPI(stability="alpha")
class TrainingTuningConfig(BaseModel):
    """Optional search settings for a single formal training request."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    enabled: bool = False
    scheduler: Literal["fifo", "asha", "hyperband"] = "fifo"
    search_alg: Literal["random", "bayesopt"] = "random"
    progress_attr: str | None = None
    scheduler_max_t: int | None = Field(default=None, ge=1)
    search_space: dict[str, Any] = Field(default_factory=dict)
    metric: str | None = Field(default=None, min_length=1)
    mode: Literal["min", "max"] | None = None
    num_samples: int = Field(default=1, ge=1)
    max_concurrent_trials: int | None = Field(default=None, ge=1)
    time_budget_s: float | None = Field(default=None, gt=0)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Preserve existing execution JSON when constructor settings are omitted."""
        payload: dict[str, Any] = handler(self)
        for name in ("scheduler", "search_alg", "progress_attr", "scheduler_max_t"):
            if name not in self.model_fields_set:
                payload.pop(name, None)
        return payload

    @model_validator(mode="after")
    def validate_search_space(self) -> TrainingTuningConfig:
        """Require a search space when the stage is active."""
        if self.enabled and not self.search_space:
            raise ValueError("enabled tuning requires a non-empty search_space")
        return self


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
    *,
    options: Mapping[str, Any] | None = None,
) -> TrialScheduler:
    """Build a scheduler only when the objective is available at its required cadence."""
    from ray.tune.schedulers import ASHAScheduler

    from tributo.exceptions import JobConfigurationError
    from tributo.training._tune_common import _SCHEDULER_MAP

    if config.scheduler != "asha":
        if config.scheduler_max_t is not None:
            raise JobConfigurationError("scheduler_max_t requires ASHA")
        constructor = _SCHEDULER_MAP[config.scheduler]
        return constructor(
            **native_options("tune.scheduler", options or {}, owned=("metric", "mode"))
        )
    progress_attr = config.progress_attr
    if progress_attr is None:
        raise JobConfigurationError("ASHA requires a progress attribute")

    registration = descriptor.registration
    resolve_reporting = registration.spec.tune_intermediate_reporting
    distribution = registration.distribution_spec
    reporting = (
        resolve_reporting(effective_config, config.metric, progress_attr, distribution)
        if resolve_reporting is not None and distribution is not None
        else None
    )
    if (
        reporting is None
        or type(reporting.first_report) is not int
        or type(reporting.max_steps) is not int
        or not 0 < reporting.first_report < reporting.max_steps
    ):
        raise JobConfigurationError(
            "ASHA requires the selected objective before training completes; use FIFO"
        )
    if any(
        path == key or path.startswith(key + ".") or key.startswith(path + ".")
        for path in search_paths
        for key in reporting.fixed_config_paths
    ):
        raise JobConfigurationError(
            "ASHA search cannot vary settings that control reporting"
        )
    return ASHAScheduler(
        **native_options(
            "tune.scheduler",
            options or {},
            {
                "time_attr": progress_attr,
                **(
                    {"max_t": config.scheduler_max_t}
                    if config.scheduler_max_t is not None
                    else {}
                ),
                "stop_last_trials": False,
            },
            defaults={"max_t": reporting.max_steps},
            owned=("metric", "mode"),
        )
    )


def build_tune_components(
    request: ExecutionRequest,
    config: TuneSearchConfig,
    descriptor: DistributedAlgorithmDescriptor,
    effective_config: Mapping[str, Any],
    search_paths: frozenset[str],
) -> tuple[ExecutionRequest, TrialScheduler, Any]:
    """Bind selected constructors once. Leave default random search to the runner."""
    from tributo.training._tune_common import _SEARCH_ALG_MAP

    options = dict(request.ray_options.get("tune", {}))
    scheduler = build_portable_scheduler(
        config,
        descriptor,
        effective_config,
        search_paths,
        options=options.pop("scheduler", {}),
    )
    factory = _SEARCH_ALG_MAP[config.search_alg]
    searcher = None
    if factory is not None:
        searcher = factory(config.metric, config.mode, options.pop("search_alg", {}))
    if options != request.ray_options.get("tune", {}):
        request = replace(request, ray_options={**request.ray_options, "tune": options})
    return request, scheduler, searcher
