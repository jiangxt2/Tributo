"""Ray Tune runner for portable distributed algorithm descriptors."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import Any

import ray
from ray.tune import ResultGrid, RunConfig, TuneConfig, Tuner
from ray.tune.integration.ray_train import TuneReportCallback
from ray.tune.schedulers import (
    ASHAScheduler,
    HyperBandScheduler,
    PopulationBasedTraining,
    PopulationBasedTrainingReplay,
)
from ray.tune.search import ConcurrencyLimiter, Searcher

from tributo._common.immutable import deep_thaw
from tributo._common.reporting.session import (
    current_policy,
    producer_scope,
    reporting_context,
)
from tributo.algorithms.api import (
    DistributedAlgorithmDescriptor,
    DistributionStrategy,
    ExecutionRequest,
    FrameworkNativePolicy,
    ResolvedAlgorithmPlan,
    ResultPolicy,
    canonical_digest,
)
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.exceptions import JobConfigurationError, JobExecutionError
from tributo.training._tune_common import (
    _DISTRIBUTION_SEARCH_PATHS,
    _extract_target_metric,
)
from tributo.training.algorithm_spec import Capability
from tributo.training.config import apply_dot_overrides
from tributo.training.tune_space import (
    _check_search_prefix_conflict,
    _validate_search_param_path,
    _validate_search_target,
)
from tributo.util.annotations import PublicAPI

_trial_reporter: ContextVar[TuneReportCallback | None] = ContextVar(
    "portable_tune_reporter", default=None
)
_XGBOOST_REPORT_KEY = "_tributo_xgboost_recovery"


class _IntermediateReportCallback(TuneReportCallback):
    """Forward XGBoost training reports without forwarding its final report."""

    def __init__(self, metric: str, progress_attr: str) -> None:
        super().__init__()
        self._metric = metric
        self._progress_attr = progress_attr
        self._last_progress: float | None = None

    def after_report(
        self, run_context: Any, metrics: list[dict[str, Any]], checkpoint: Any
    ) -> None:
        values = metrics[0]
        phase = values.get(_XGBOOST_REPORT_KEY)
        if not isinstance(phase, Mapping) or phase.get("phase") != "training":
            return
        if self._progress_attr not in values:
            raise JobExecutionError(
                f"XGBoost training report is missing progress attribute "
                f"{self._progress_attr!r}"
            )
        if self._metric not in values:
            return
        progress = _extract_target_metric(values, self._progress_attr)
        if self._last_progress is not None and progress <= self._last_progress:
            return
        objective = _extract_target_metric(values, self._metric)
        self._last_progress = progress
        super().after_report(
            run_context,
            [{self._metric: objective, self._progress_attr: progress}],
            None,
        )


def _fit_only_plan(plan: ResolvedAlgorithmPlan) -> ResolvedAlgorithmPlan:
    """Derive an internal trial plan without publishing a formal Bundle."""
    distribution = plan.distribution_spec
    if distribution is None:
        raise JobConfigurationError("portable Tune requires a DistributionSpec")
    fit_only_distribution = replace(
        distribution,
        result_policy=ResultPolicy.FIT_ONLY,
    )
    runtime = replace(
        plan.runtime,
        distribution_digest=fit_only_distribution.digest,
        resume_from=None,
    )
    provisional = replace(
        plan,
        plan_id="0" * 64,
        runtime=runtime,
        distribution_spec=fit_only_distribution,
        contract_bindings=None,
    )
    return replace(
        provisional,
        plan_id=canonical_digest(provisional.to_dict(include_plan_id=False)),
    )


def _trial_request(
    base: ExecutionRequest,
    sampled_values: dict[str, Any],
    *,
    checkpoint_dir: str,
    trial_id: str | None = None,
) -> ExecutionRequest:
    algorithm_request = base.algorithm_request
    config = apply_dot_overrides(
        deep_thaw(algorithm_request.algorithm_config),
        sampled_values,
    )
    runtime = config.get("runtime")
    if runtime is not None:
        if not isinstance(runtime, dict):
            raise JobConfigurationError(
                "portable Tune runtime config must be a mapping"
            )
        runtime["checkpoint_dir"] = checkpoint_dir
    ray_config = config.get("ray")
    if trial_id and isinstance(ray_config, dict):
        storage = ray_config.get("storage_path")
        if isinstance(storage, str) and storage:
            ray_config["storage_path"] = f"{storage.rstrip('/')}/tune-{trial_id}"
    return replace(
        base,
        algorithm_request=replace(
            algorithm_request,
            algorithm_config=config,
        ),
        resume_from=None,
    )


def _trial_checkpoint_enabled(plan: ResolvedAlgorithmPlan) -> bool:
    """Return whether the existing portable checkpoint files apply to this plan."""
    return not (
        plan.distribution_spec is not None
        and plan.distribution_spec.strategy is DistributionStrategy.RAY_TRAIN_TORCH
    )


def resolve_tune_objective(
    descriptor: DistributedAlgorithmDescriptor,
    request: ExecutionRequest,
    metric: str | None,
    mode: str | None,
    *,
    search_paths: Iterable[str] = (),
) -> tuple[str, str]:
    """Resolve the objective before Tune allocates workers."""
    if mode is not None and mode not in {"min", "max"}:
        raise JobConfigurationError("Tune optimization mode must be min or max")
    spec = descriptor.registration.spec
    declared = {objective.name: objective for objective in spec.tune_objectives}
    if not declared:
        if not metric:
            raise JobConfigurationError("portable Tune requires a target metric")
        return metric, mode or "min"

    effective_config = {
        **spec.default_config,
        **request.algorithm_request.algorithm_config,
    }
    available_objectives = (
        spec.tune_available_objectives(effective_config, frozenset(search_paths))
        if spec.tune_available_objectives is not None
        else None
    )
    if metric is None and available_objectives is not None:
        metric = next(iter(available_objectives), None)
        if metric not in declared:
            raise JobConfigurationError(
                f"Set an explicit Tune metric for {descriptor.name}; "
                "the effective configuration does not select a default"
            )
    selected = metric if metric is not None else next(iter(declared))
    objective = declared.get(selected)
    default_mode: str
    if objective is not None:
        role = objective.required_role
        default_mode = objective.mode
    else:
        native_role, _, native_name = selected.partition("-")
        value: object = effective_config
        for key in (spec.tune_native_metrics or "").split("."):
            value = value.get(key) if isinstance(value, Mapping) else None
        names = {value} if isinstance(value, str) else value
        if (
            native_role not in {"train", "validation"}
            or not isinstance(names, (set, list, tuple))
            or native_name not in names
        ):
            available = ", ".join(declared)
            native_hint = (
                " or a configured native metric" if spec.tune_native_metrics else ""
            )
            raise JobConfigurationError(
                f"Unknown Tune objective {selected!r} for {descriptor.name}; "
                f"choose one of {available}{native_hint}"
            )
        if mode is None:
            raise JobConfigurationError(f"Set the optimization mode for {selected!r}")
        role = native_role
        default_mode = mode
    if role is not None and role not in {
        binding.name for binding in request.algorithm_request.input_bindings.bindings
    }:
        raise JobConfigurationError(
            f"Tune objective {selected!r} requires a {role!r} input binding"
        )
    if available_objectives is not None and selected not in available_objectives:
        available = ", ".join(available_objectives) or "none"
        raise JobConfigurationError(
            f"Tune objective {selected!r} for {descriptor.name} will not be reported "
            f"with the effective configuration; available objectives: {available}"
        )
    return selected, mode or default_mode


def _validate_tune_config(tune_config: TuneConfig, progress_attr: str | None) -> str:
    metric = tune_config.metric
    if not isinstance(metric, str) or not metric:
        raise JobConfigurationError("portable Tune requires a target metric")
    if progress_attr is not None and (not progress_attr or progress_attr == metric):
        raise JobConfigurationError(
            "progress_attr must be non-empty and differ from the metric"
        )
    scheduler = tune_config.scheduler
    if isinstance(scheduler, str):
        raise JobConfigurationError("portable Tune requires a scheduler object")
    if progress_attr and isinstance(scheduler, HyperBandScheduler):
        raise JobConfigurationError(
            "portable Tune intermediate metrics do not support HyperBand "
            "pause and resume; use ASHA or FIFO"
        )
    if isinstance(scheduler, (PopulationBasedTraining, PopulationBasedTrainingReplay)):
        raise JobConfigurationError(
            "portable Tune does not support PopulationBasedTraining"
        )
    if (
        progress_attr
        and isinstance(scheduler, ASHAScheduler)
        and scheduler._time_attr != progress_attr
    ):
        raise JobConfigurationError(
            "ASHA time_attr must match portable Tune progress_attr"
        )
    return metric


@PublicAPI(stability="alpha")
class PortableTuneRunner:
    """Tune one Wheel algorithm through its normal distributed Core Runtime.

    Pass Ray's ``TuneConfig`` and a flat dot-path ``param_space`` dictionary
    for native Tune configuration. Supply a Ray ``RunConfig`` to ``run``.
    Pass scheduler objects rather than strings. For XGBoost intermediate
    reports, set ``progress_attr`` and configure ASHA's ``time_attr`` to match.
    Torch trials reserve one CPU for the Tune driver. Ray Train reserves the
    workers separately. The Torch strategy runs one trial at a time and
    accepts the default search algorithm or a Ray ``Searcher`` with a limit of one.
    """

    def __init__(
        self,
        descriptor: DistributedAlgorithmDescriptor,
        request: ExecutionRequest,
        tune_config: TuneConfig,
        search_space: dict[str, Any],
        input_context: InputExecutionContext,
        resolution_context: InputResolutionContext,
        *,
        progress_attr: str | None = None,
    ) -> None:
        if descriptor.name != request.algorithm_request.algorithm:
            raise JobConfigurationError(
                "portable Tune descriptor and request algorithm identities differ"
            )
        if Capability.TUNABLE not in descriptor.registration.spec.capabilities:
            raise JobConfigurationError(
                f"Algorithm {descriptor.name!r} does not declare Capability.TUNABLE"
            )
        if request.profile.value != "cluster":
            raise JobConfigurationError(
                "portable Tune trials must attach to an initialized Ray cluster"
            )
        if request.resume_from is not None:
            raise JobConfigurationError(
                "portable Tune does not support resuming from a training checkpoint"
            )
        if not isinstance(tune_config, TuneConfig) or not isinstance(
            search_space, dict
        ):
            raise JobConfigurationError(
                "portable Tune requires Ray TuneConfig and a dict param_space"
            )
        seen: set[str] = set()
        effective_config = deep_thaw(descriptor.registration.spec.default_config)
        effective_config.update(deep_thaw(request.algorithm_request.algorithm_config))
        optional_sections = descriptor.registration.implementation.tune_config_sections
        for path, value in search_space.items():
            _validate_search_param_path(path)
            _check_search_prefix_conflict(path, seen)
            seen.add(path)
            if any(
                path == restricted
                or path.startswith(restricted + ".")
                or restricted.startswith(path + ".")
                for restricted in _DISTRIBUTION_SEARCH_PATHS
            ):
                raise JobConfigurationError(
                    f"distributed topology is not a Tune hyperparameter: {path}"
                )
            if isinstance(value, Mapping) and set(value) != {"grid_search"}:
                raise JobConfigurationError(
                    "portable Tune param_space must use flat dot-path keys"
                )
            _validate_search_target(
                effective_config, path, optional_sections=optional_sections
            )
        distribution = descriptor.registration.distribution_spec
        if distribution is None:
            raise JobConfigurationError("portable Tune descriptor is not distributed")
        if (
            request.worker_count != 1
            and not distribution.supported_worker_range.contains(request.worker_count)
        ):
            raise JobConfigurationError(
                "portable Tune worker count is outside the descriptor range"
            )
        request = replace(
            request,
            algorithm_request=replace(
                request.algorithm_request,
                algorithm_config=effective_config,
            ),
        )
        metric, mode = resolve_tune_objective(
            descriptor,
            request,
            tune_config.metric,
            tune_config.mode,
            search_paths=search_space,
        )
        _validate_tune_config(
            replace(tune_config, metric=metric, mode=mode), progress_attr
        )
        self._descriptor = descriptor
        self._request = request
        self._input_context = input_context
        self._resolution_context = resolution_context
        self._metric_name = metric
        self._progress_attr = progress_attr
        self._ray_tune_config = tune_config
        self._ray_param_space = search_space
        self._search_keys = frozenset(search_space)

    def _trainable(self) -> Any:
        request = self._request
        input_context = self._input_context
        resolution_context = self._resolution_context
        metric_name = self._metric_name
        progress_attr = self._progress_attr
        search_keys = self._search_keys
        reporting_policy = current_policy()

        def trainable(sampled_values: dict[str, Any]) -> None:
            unexpected = sampled_values.keys() - search_keys
            if unexpected:
                raise JobConfigurationError(
                    f"portable Tune received undeclared parameters: {sorted(map(str, unexpected))}"
                )
            from ray import tune as ray_tune

            with producer_scope(reporting_policy, ray_worker=True) as session:
                identity: dict[str, str] = {}
                if session is not None:
                    try:
                        identity["trial_id"] = ray_tune.get_context().get_trial_id()
                    except Exception:
                        session.diagnose("sender.trial_id_unavailable")
                with reporting_context(**identity):
                    execute_trial(sampled_values, ray_tune)

        def execute_trial(sampled_values: dict[str, Any], ray_tune: Any) -> None:
            from ray.train import Checkpoint

            from tributo.algorithms import build_algorithm_dispatcher
            from tributo.training.portable_tune import _trial_reporter

            context = ray_tune.get_context()
            trial_dir = Path(context.get_trial_dir())
            checkpoint_dir = trial_dir / "algorithm-checkpoint"
            trial_request = _trial_request(
                request,
                sampled_values,
                checkpoint_dir=str(checkpoint_dir),
                trial_id=trial_dir.name,
            )
            dispatcher = build_algorithm_dispatcher()
            plan = dispatcher.plan(
                trial_request, resolution_context, request.worker_count == 1
            )
            reporter = (
                _IntermediateReportCallback(metric_name, progress_attr)
                if progress_attr
                and plan.distribution_spec is not None
                and plan.distribution_spec.strategy
                is DistributionStrategy.FRAMEWORK_NATIVE
                and isinstance(plan.distribution_spec.policy, FrameworkNativePolicy)
                and plan.distribution_spec.policy.framework == "xgboost-rabit"
                else None
            )
            token = _trial_reporter.set(reporter)
            try:
                result = dispatcher.execute_plan(_fit_only_plan(plan), input_context)
            finally:
                _trial_reporter.reset(token)
            metric = _extract_target_metric(result.execution.metrics, metric_name)
            metrics = {metric_name: metric}
            if progress_attr and progress_attr in result.execution.metrics:
                metrics[progress_attr] = _extract_target_metric(
                    result.execution.metrics, progress_attr
                )
            if not _trial_checkpoint_enabled(plan):
                ray_tune.report(metrics)
                return
            manifest = checkpoint_dir / "manifest.json"
            state = checkpoint_dir / "state.bin"
            if manifest.is_file() and state.is_file():
                ray_tune.report(
                    metrics,
                    checkpoint=Checkpoint.from_directory(checkpoint_dir),
                )
            else:
                ray_tune.report(metrics)

        return trainable

    def run(
        self,
        *,
        run_config: RunConfig,
    ) -> ResultGrid:
        """Run fit-only trials and return Ray Tune's immutable ResultGrid."""
        if not ray.is_initialized():
            raise JobExecutionError(
                "portable Tune requires an initialized Ray cluster connection"
            )
        metric, mode = resolve_tune_objective(
            self._descriptor,
            self._request,
            self._ray_tune_config.metric,
            self._ray_tune_config.mode,
            search_paths=self._search_keys,
        )
        tune_config = replace(self._ray_tune_config, metric=metric, mode=mode)
        self._metric_name = _validate_tune_config(tune_config, self._progress_attr)
        from ray.tune.execution.placement_groups import PlacementGroupFactory

        distribution = self._descriptor.registration.distribution_spec
        assert distribution is not None
        bundles: list[dict[str, float]] = [{"CPU": 1}]
        if distribution.strategy is DistributionStrategy.RAY_TRAIN_TORCH:
            # Multiple Tune drivers could starve Ray Train's worker groups.
            if tune_config.max_concurrent_trials not in (None, 1):
                raise JobConfigurationError(
                    "portable Torch Tune requires max_concurrent_trials=1 or None"
                )
            search_alg = tune_config.search_alg
            if isinstance(search_alg, ConcurrencyLimiter):
                if search_alg.max_concurrent != 1:
                    raise JobConfigurationError(
                        "portable Torch Tune requires ConcurrencyLimiter(max_concurrent=1)"
                    )
                tune_config.max_concurrent_trials = None
            elif search_alg is None or isinstance(search_alg, Searcher):
                tune_config.max_concurrent_trials = 1
            else:
                raise JobConfigurationError(
                    "portable Torch Tune requires the default search algorithm or a Ray Searcher"
                )
        else:
            resources = (
                self._request.resources_per_worker or distribution.resources_per_worker
            )
            worker_bundle = {
                "CPU": resources.num_cpus,
                "GPU": resources.num_gpus,
                **dict(resources.custom),
            }
            if resources.memory_bytes is not None:
                worker_bundle["memory"] = resources.memory_bytes
            bundles.extend(worker_bundle for _ in range(self._request.worker_count))
        placement = PlacementGroupFactory(bundles, strategy="SPREAD")
        from ray import tune as ray_tune

        trainable = ray_tune.with_resources(self._trainable(), placement)
        tuner = Tuner(
            trainable=trainable,
            param_space=self._ray_param_space,
            tune_config=tune_config,
            run_config=run_config,
        )
        return tuner.fit()


@PublicAPI(stability="beta")
def extract_best_params(
    result_grid: ResultGrid,
    metric: str = "loss",
    mode: str = "min",
) -> dict[str, Any]:
    """Extract the best trial's hyperparameters from a ResultGrid.

    Args:
        result_grid: Return value of PortableTuneRunner.run().
        metric: Optimization metric name.
        mode: Optimization direction (min/max).

    Returns:
        Hyperparameter dictionary of the best trial.

    Raises:
        JobExecutionError: When the best trial has no available configuration.
    """
    try:
        best_result = result_grid.get_best_result(metric=metric, mode=mode)
    except RuntimeError as exc:
        raise JobExecutionError(
            f"No best result found for metric='{metric}', mode='{mode}'. "
            "This usually means all trials failed or no trial reported the metric."
        ) from exc
    if best_result.config is None:
        raise JobExecutionError(
            f"No valid config found in best result for metric={metric}, mode={mode}"
        )
    return best_result.config


__all__ = ["PortableTuneRunner", "extract_best_params"]
