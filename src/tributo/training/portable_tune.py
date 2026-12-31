"""Ray Tune runner for portable distributed algorithm descriptors."""

from __future__ import annotations

import inspect
import os
import signal
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import ray
from ray.tune import Result, ResultGrid, RunConfig, TuneConfig, Tuner
from ray.tune.integration.ray_train import TuneReportCallback
from ray.tune.result import DONE
from ray.tune.schedulers import (
    ASHAScheduler,
    HyperBandScheduler,
    PopulationBasedTraining,
    PopulationBasedTrainingReplay,
)
from ray.tune.search import ConcurrencyLimiter, Searcher

from tributo._common.immutable import deep_thaw
from tributo._common.ray_options import check_tune_budget, native_options, tune_options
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
    TorchPolicy,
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
_trial_round_reporter: ContextVar[_RoundReportCallback | None] = ContextVar(
    "portable_tune_round_reporter", default=None
)
_XGBOOST_REPORT_KEY = "_tributo_xgboost_recovery"
_TORCH_REPORT_KEY = "_tributo_torch_training"
_TRAINING_COMPLETED = "_tributo_training_completed"


@contextmanager
def _reject_partial_search_on_interrupt() -> Iterator[None]:
    """Have Ray clean up the search and propagate Ctrl+C as a failure."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def abort(_signum: int, _frame: object) -> None:
        raise JobExecutionError("Tune search was interrupted")

    flag = "TUNE_DISABLE_SIGINT_HANDLER"
    previous_flag = os.environ.get(flag)
    previous_handler = signal.signal(signal.SIGINT, abort)
    os.environ[flag] = "1"
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if previous_flag is None:
            os.environ.pop(flag, None)
        else:
            os.environ[flag] = previous_flag


def validate_tuning_paths(
    descriptor: DistributedAlgorithmDescriptor,
    effective_config: dict[str, Any],
    paths: Iterable[str],
) -> None:
    """Validate paths shared by the trial space and formal training overrides."""
    seen: set[str] = set()
    optional_sections = descriptor.registration.implementation.tune_config_sections
    for path in paths:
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
                f"execution settings are not Tune hyperparameters: {path}"
            )
        _validate_search_target(
            effective_config, path, optional_sections=optional_sections
        )


def _intermediate_metrics(
    values: Mapping[str, Any],
    metric: str,
    progress_attr: str,
    last_progress: float | None,
) -> tuple[dict[str, int | float], float] | None:
    if progress_attr not in values:
        raise JobExecutionError(
            f"training report is missing progress attribute {progress_attr!r}"
        )
    if metric not in values:
        return None
    progress = _extract_target_metric(values, progress_attr)
    if last_progress is not None and progress <= last_progress:
        return None
    objective = _extract_target_metric(values, metric)
    return {metric: objective, progress_attr: progress}, progress


class _IntermediateReportCallback(TuneReportCallback):
    """Forward periodic Ray Train reports without forwarding final reports."""

    def __init__(self, metric: str, progress_attr: str) -> None:
        super().__init__()
        self._metric = metric
        self._progress_attr = progress_attr
        self._last_progress: float | None = None

    @property
    def progress_attr(self) -> str:
        return self._progress_attr

    def after_report(
        self, run_context: Any, metrics: list[dict[str, Any]], checkpoint: Any
    ) -> None:
        values = metrics[0]
        xgboost_phase = values.get(_XGBOOST_REPORT_KEY)
        torch_phase = values.get(_TORCH_REPORT_KEY)
        if not any(
            isinstance(phase, Mapping) and phase.get("phase") == "training"
            for phase in (xgboost_phase, torch_phase)
        ):
            return
        selected = _intermediate_metrics(
            values, self._metric, self._progress_attr, self._last_progress
        )
        if selected is None:
            return
        forwarded, self._last_progress = selected
        super().after_report(run_context, [forwarded], None)


class _RoundReportCallback:
    """Forward iterative optimization rounds from the Tune trainable."""

    def __init__(
        self,
        metric: str,
        progress_attr: str,
        report: Callable[[dict[str, int | float]], None],
    ) -> None:
        self._metric = metric
        self._progress_attr = progress_attr
        self._report = report
        self.last_progress: float | None = None

    def after_round(
        self,
        metrics: Mapping[str, int | float],
        round_index: int,
        *,
        intermediate: bool = True,
    ) -> None:
        if not intermediate:
            self.last_progress = round_index + 1
            return
        selected = _intermediate_metrics(
            {**metrics, self._progress_attr: round_index + 1},
            self._metric,
            self._progress_attr,
            self.last_progress,
        )
        if selected is None:
            return
        forwarded, self.last_progress = selected
        self._report(forwarded)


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
        ray_options={
            k: v for k, v in base.ray_options.items() if k not in {"tune", "init"}
        },
        tuning=None,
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
        # Implementations share an AlgorithmSpec, but a Recipe can only report
        # the losses and metrics declared by its own policy.
        distribution = descriptor.registration.distribution_spec
        policy = distribution.policy if distribution is not None else None
        if isinstance(policy, TorchPolicy) and policy.loop_owner == "core_recipe":
            reported = set(policy.metric_reducers) | set(
                getattr(policy, "stateful_metrics", {})
            )
            split, _, base = selected.partition("_")
            is_evaluation = split in {"val", "test"} and (
                base == "loss" or (base != "train_loss" and base in reported)
            )
            if selected not in reported and not is_evaluation:
                raise JobConfigurationError(
                    f"Tune objective {selected!r} is not reported by the selected Torch Recipe"
                )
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
    # JSON budgets are validated on input. Direct TuneConfig callers can
    # use Ray's num_samples=-1 with a time budget or a RunConfig stopper.
    metric = tune_config.metric
    if not isinstance(metric, str) or not metric:
        raise JobConfigurationError("portable Tune requires a target metric")
    if progress_attr is not None and (not progress_attr or progress_attr == metric):
        raise JobConfigurationError(
            "progress_attr must be non-empty and differ from the metric"
        )
    if progress_attr == DONE:
        raise JobConfigurationError(
            f"progress_attr {DONE!r} is reserved by Ray Tune for trial completion"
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


def _merge_run_config(run_config: RunConfig, options: Mapping[str, Any]) -> RunConfig:
    """Apply JSON overrides to the Tune objects initialized by RunConfig."""
    changes = tune_options(options, "run_config")
    if not changes:
        return run_config
    if "callbacks" in changes:
        raise JobConfigurationError(
            "ray_options.tune.run_config.callbacks cannot replace SDK callbacks"
        )
    for name in ("failure_config", "checkpoint_config"):
        if name not in changes:
            continue
        fields = changes[name]
        if not isinstance(fields, Mapping):
            raise JobConfigurationError(
                f"ray_options.tune.run_config.{name} must be an object"
            )
        current = getattr(run_config, name)
        if (
            name == "failure_config"
            and current.fail_fast
            and "fail_fast" in fields
            and fields["fail_fast"] != current.fail_fast
        ):
            raise JobConfigurationError(
                "ray_options.tune.run_config.failure_config.fail_fast conflicts "
                "with the configured fail_fast setting"
            )
        changes[name] = replace(current, **fields)
    return replace(run_config, **changes)


@PublicAPI(stability="alpha")
class PortableTuneRunner:
    """Tune one Wheel algorithm through its normal distributed Core Runtime.

    Pass Ray's ``TuneConfig`` and a flat dot-path ``param_space`` dictionary
    for native Tune configuration. Supply a Ray ``RunConfig`` to ``run``.
    Pass scheduler objects rather than strings. For intermediate reports, set
    ``progress_attr`` and configure ASHA's ``time_attr`` to match. XGBoost
    reports periodic boosting rounds, TorchRecipe reports epochs, and iterative
    optimization reports rounds. Other algorithms retain final-only reporting.
    Torch trials reserve one CPU for the Tune driver. Ray Train reserves the
    workers separately. The Torch strategy runs one trial at a time and
    accepts the default search algorithm or a Ray ``Searcher`` with a limit of one.
    """

    _report_completion = False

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
        report_completion: bool = False,
    ) -> None:
        if descriptor.name != request.algorithm_request.algorithm:
            raise JobConfigurationError(
                "portable Tune descriptor and request algorithm identities differ"
            )
        implementation_id = descriptor.registration.implementation.implementation_id
        requested_id = request.algorithm_request.implementation_id
        if requested_id is not None and requested_id != implementation_id:
            raise JobConfigurationError(
                f"portable Tune request implementation_id {requested_id!r} "
                f"conflicts with descriptor {implementation_id!r}"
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
        tune_sections = request.ray_options.get("tune", {})
        if tune_sections.get("scheduler"):
            raise JobConfigurationError(
                "Configure scheduler options when constructing the selected scheduler"
            )
        report_options = native_options(
            "tune.report",
            tune_sections.get("report", {}),
            owned=("metrics", "checkpoint"),
        )
        if report_options:
            from ray import tune as ray_tune

            try:
                inspect.signature(ray_tune.report).bind({}, **report_options)
            except TypeError as exc:
                raise JobConfigurationError(
                    "Unsupported tune.report options for this Ray version"
                ) from exc
        native_config = tune_sections.get("tune_config", {})
        if native_config:
            for key in ("scheduler", "search_alg"):
                if key in native_config and getattr(tune_config, key) is not None:
                    raise JobConfigurationError(
                        f"ray_options.tune.tune_config.{key} conflicts with the configured {key}"
                    )
            # Direct callers can also provide an existing Ray TuneConfig.
            declared = {
                key: value
                for key, value in (
                    (
                        "num_samples",
                        tune_config.num_samples
                        if tune_config.num_samples != 1
                        else None,
                    ),
                    ("max_concurrent_trials", tune_config.max_concurrent_trials),
                    ("time_budget_s", tune_config.time_budget_s),
                )
                if value is not None
            }
            check_tune_budget(request.ray_options, declared)
            tune_config = replace(
                tune_config, **tune_options(request.ray_options, "tune_config")
            )
        if tune_sections.get("search_alg") and tune_config.search_alg is not None:
            raise JobConfigurationError(
                "Configure search options when constructing the selected search algorithm"
            )
        effective_config = deep_thaw(descriptor.registration.spec.default_config)
        effective_config.update(deep_thaw(request.algorithm_request.algorithm_config))
        validate_tuning_paths(descriptor, effective_config, search_space)
        limit_key = descriptor.registration.spec.iteration_limit_config_key
        if isinstance(tune_config.scheduler, ASHAScheduler) and limit_key is not None:
            if limit_key in search_space:
                raise JobConfigurationError(
                    f"ASHA requires a fixed {limit_key}; use FIFO to tune it"
                )
            if effective_config.get(limit_key) == 1:
                raise JobConfigurationError(
                    "ASHA needs at least two rounds for intermediate reporting; use FIFO"
                )
        for value in search_space.values():
            if isinstance(value, Mapping) and set(value) != {"grid_search"}:
                raise JobConfigurationError(
                    "portable Tune param_space must use flat dot-path keys"
                )
        distribution = descriptor.registration.distribution_spec
        if distribution is None:
            raise JobConfigurationError("portable Tune descriptor is not distributed")
        if not distribution.supports_fit_only(request.profile, request.worker_count):
            raise JobConfigurationError(
                "portable Tune worker count is outside the descriptor range"
            )
        request = replace(
            request,
            algorithm_request=replace(
                request.algorithm_request,
                implementation_id=implementation_id,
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
        if report_completion and {DONE, _TRAINING_COMPLETED, "trial_id"} & {
            metric,
            progress_attr,
        }:
            raise JobConfigurationError(
                "Tune objective or progress uses a reserved name"
            )
        self._report_completion = report_completion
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
        report_completion = self._report_completion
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
            from tributo.training.portable_tune import (
                _RoundReportCallback,
                _trial_reporter,
                _trial_round_reporter,
            )

            report_options = native_options(
                "tune.report",
                request.ray_options.get("tune", {}).get("report", {}),
                owned=("metrics", "checkpoint"),
            )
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
            plan = dispatcher.plan(trial_request, resolution_context, fit_only=True)
            distribution = plan.distribution_spec
            reporter = (
                _IntermediateReportCallback(metric_name, progress_attr)
                if progress_attr
                and distribution is not None
                and (
                    distribution.strategy is DistributionStrategy.RAY_TRAIN_TORCH
                    or (
                        distribution.strategy is DistributionStrategy.FRAMEWORK_NATIVE
                        and isinstance(distribution.policy, FrameworkNativePolicy)
                        and distribution.policy.framework == "xgboost-rabit"
                    )
                )
                else None
            )
            round_reporter = (
                _RoundReportCallback(
                    metric_name,
                    progress_attr,
                    partial(ray_tune.report, **report_options),
                )
                if progress_attr
                and distribution is not None
                and distribution.strategy
                is DistributionStrategy.RAY_ITERATIVE_OPTIMIZATION
                else None
            )
            token = _trial_reporter.set(reporter)
            round_token = _trial_round_reporter.set(round_reporter)
            try:
                result = dispatcher.execute_plan(plan, input_context)
            finally:
                _trial_round_reporter.reset(round_token)
                _trial_reporter.reset(token)
            if report_completion and result.execution.status != "succeeded":
                raise JobExecutionError("Tune trial training failed")
            metric = _extract_target_metric(result.execution.metrics, metric_name)
            metrics = {metric_name: metric}
            if report_completion:
                metrics[_TRAINING_COMPLETED] = True
            if (
                progress_attr
                and round_reporter is not None
                and round_reporter.last_progress is not None
            ):
                metrics[progress_attr] = round_reporter.last_progress
            elif progress_attr and progress_attr in result.execution.metrics:
                metrics[progress_attr] = _extract_target_metric(
                    result.execution.metrics, progress_attr
                )
            if _trial_checkpoint_enabled(plan):
                manifest = checkpoint_dir / "manifest.json"
                state = checkpoint_dir / "state.bin"
                if manifest.is_file() and state.is_file():
                    ray_tune.report(
                        metrics,
                        checkpoint=Checkpoint.from_directory(checkpoint_dir),
                        **report_options,
                    )
                    return
            ray_tune.report(metrics, **report_options)

        return trainable

    def run(
        self,
        *,
        run_config: RunConfig,
        trainer_owns_workers: bool = False,
    ) -> ResultGrid:
        """Run fit-only trials and return Ray Tune's immutable ResultGrid.

        Set trainer_owns_workers when the caller delegates worker placement to
        the trainer. Tune reserves a driver and runs one trial at a time.
        """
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
        if (
            distribution.strategy is DistributionStrategy.RAY_TRAIN_TORCH
            or trainer_owns_workers
        ):
            trainer = (
                "Torch"
                if distribution.strategy is DistributionStrategy.RAY_TRAIN_TORCH
                else "trainer-owned"
            )
            # Multiple Tune drivers could starve Ray Train's worker groups.
            if tune_config.max_concurrent_trials not in (None, 1):
                raise JobConfigurationError(
                    f"portable {trainer} Tune requires max_concurrent_trials=1 or None"
                )
            search_alg = tune_config.search_alg
            if isinstance(search_alg, ConcurrencyLimiter):
                if search_alg.max_concurrent != 1:
                    raise JobConfigurationError(
                        f"portable {trainer} Tune requires ConcurrencyLimiter(max_concurrent=1)"
                    )
                tune_config.max_concurrent_trials = None
            elif search_alg is None or isinstance(search_alg, Searcher):
                tune_config.max_concurrent_trials = 1
            else:
                raise JobConfigurationError(
                    f"portable {trainer} Tune requires the default search algorithm or a Ray Searcher"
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
        options = self._request.ray_options
        random_options = options.get("tune", {}).get("search_alg", {})
        if random_options:
            from ray.tune.search import BasicVariantGenerator

            # Ray ignores max_concurrent_trials for a pre-built SearchAlgorithm.
            tune_config.search_alg = BasicVariantGenerator(
                **native_options(
                    "tune.search_alg",
                    random_options,
                    {"max_concurrent": tune_config.max_concurrent_trials or 0},
                    owned=("max_concurrent",),
                )
            )
            tune_config.max_concurrent_trials = None
        placement = PlacementGroupFactory(
            bundles,
            **native_options(
                "placement_group",
                options.get("tune", {}).get("placement_group", {}),
                defaults={"strategy": "SPREAD"},
                owned=("bundles",),
            ),
        )
        run_config = _merge_run_config(run_config, options)
        from ray import tune as ray_tune

        trainable = ray_tune.with_resources(self._trainable(), placement)
        tuner = Tuner(
            **tune_options(
                options,
                "tuner",
                trainable=trainable,
                param_space=self._ray_param_space,
                tune_config=tune_config,
                run_config=run_config,
            )
        )
        if self._report_completion:
            with _reject_partial_search_on_interrupt():
                return tuner.fit()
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


@PublicAPI(stability="alpha")
def select_completed_trial(
    results: Iterable[Result],
    metric: str,
    mode: str,
    search_paths: frozenset[str],
) -> dict[str, Any]:
    """Select a finite terminal objective from trials with completion reporting."""
    if mode not in {"min", "max"}:
        raise JobConfigurationError("Tune mode must be min or max")
    best: dict[str, Any] | None = None
    for result in results:
        metrics = result.metrics or {}
        parameters = result.config
        if (
            result.error is not None
            or metrics.get(DONE) is not True
            or metrics.get(_TRAINING_COMPLETED) is not True
            or parameters is None
            or parameters.keys() != search_paths
        ):
            continue
        try:
            value = _extract_target_metric(metrics, metric)
        except JobExecutionError:
            continue
        if best is not None and (
            (mode == "min" and value >= best["objective_value"])
            or (mode == "max" and value <= best["objective_value"])
        ):
            continue
        best = {
            "parameters": parameters,
            "metric": metric,
            "mode": mode,
            "objective_value": value,
        }
        trial_id = metrics.get("trial_id")
        if isinstance(trial_id, str) and trial_id:
            best["trial_id"] = trial_id
    if best is None:
        raise JobExecutionError("Tune found no eligible completed trial")
    return best


__all__ = ["PortableTuneRunner", "extract_best_params", "select_completed_trial"]
