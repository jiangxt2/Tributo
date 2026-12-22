"""Optional Tune stage for the existing formal training workflow."""

from __future__ import annotations

import math
import os
import signal
import threading
import uuid
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import ray
from ray.tune import Result, RunConfig, TuneConfig
from ray.tune.result import DONE

from tributo._common.immutable import deep_thaw
from tributo.algorithms.api import (
    AlgorithmOperation,
    ExecutionProfile,
    ExecutionRequest,
    FrameworkNativePolicy,
    InputBindingSet,
    ResolvedAlgorithmPlan,
)
from tributo.algorithms.core.runtime import RayRuntimeManager
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.exceptions import JobConfigurationError, TrainingTuningError
from tributo.training._tune_common import _join_storage_path
from tributo.training.config import apply_dot_overrides
from tributo.training.features.ray_preprocessing import RayPreprocessorState
from tributo.training.portable_tune import (
    _TRAINING_COMPLETED,
    PortableTuneRunner,
    resolve_tune_objective,
)
from tributo.training.registry import _registry
from tributo.training.tune_space import parse_search_space_mapping, to_ray_param_space


@contextmanager
def _interrupt_training_on_sigint() -> Iterator[None]:
    """Keep Tune from turning Ctrl+C into a partial successful search."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def cancel(_signal: int, _frame: object) -> None:
        raise TrainingTuningError("training tuning was interrupted")

    name = "TUNE_DISABLE_SIGINT_HANDLER"
    previous_setting = os.environ.get(name)
    previous_handler = signal.signal(signal.SIGINT, cancel)
    os.environ[name] = "1"
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if previous_setting is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous_setting


def _select_trial(
    results: Iterable[Result], metric: str, mode: str, search_paths: set[str]
) -> dict[str, Any]:
    """Return data from one successful, finite terminal report."""
    best: dict[str, Any] | None = None
    for result in results:
        metrics = result.metrics or {}
        value = metrics.get(metric)
        if (
            result.error is not None
            or metrics.get(DONE) is not True
            or metrics.get(_TRAINING_COMPLETED) is not True
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or result.config is None
            or set(result.config) != search_paths
        ):
            continue
        if best is not None:
            current = best["objective_value"]
            if (mode == "min" and value >= current) or (
                mode == "max" and value <= current
            ):
                continue
        best = {
            "parameters": result.config,
            "metric": metric,
            "mode": mode,
            "objective_value": value,
        }
        trial_id = metrics.get("trial_id")
        if isinstance(trial_id, str) and trial_id:
            best["trial_id"] = trial_id
    if best is None:
        raise TrainingTuningError("training tuning found no eligible trial")
    return best


@contextmanager
def tune_training_request(
    request: ExecutionRequest,
    base_plan: ResolvedAlgorithmPlan,
    context: InputExecutionContext,
    resolution_context: InputResolutionContext | None,
    runtime_manager: RayRuntimeManager,
) -> Iterator[tuple[ExecutionRequest, dict[str, Any]]]:
    """Run fit-only trials and retain the original runtime for formal training."""
    tuning = request.tuning
    assert tuning is not None and tuning.enabled
    algorithm = request.algorithm_request
    if (
        algorithm.operation is not AlgorithmOperation.FIT
        or request.resume_from is not None
    ):
        raise JobConfigurationError("training tuning requires FIT without resume_from")
    descriptor = _registry.distributed_descriptor(
        algorithm.algorithm,
        algorithm.operation,
        base_plan.implementation.implementation_id,
    )
    distribution = descriptor.registration.distribution_spec
    assert distribution is not None
    if (
        isinstance(distribution.policy, FrameworkNativePolicy)
        and distribution.policy.framework == "lightgbm-data-parallel"
    ):
        raise JobConfigurationError(
            "automatic training tuning is not supported for LightGBM"
        )
    bindings = algorithm.input_bindings
    if bindings.primary_role != "train":
        raise JobConfigurationError("training tuning requires the train input role")
    eligible_bindings = tuple(
        binding
        for binding in bindings.bindings
        if binding.name in {"train", "validation"}
    )
    references = {binding.reference for binding in eligible_bindings}
    execution_references = set(references)
    preprocessing = algorithm.preprocessing or {}
    if preprocessing.get("kind") == "ray_data":
        reference = preprocessing.get("reference")
        if isinstance(reference, str):
            if not isinstance(context.values.get(reference), RayPreprocessorState):
                raise JobConfigurationError(
                    "native Ray preprocessor reference is missing"
                )
            execution_references.add(reference)
    if any(
        binding.name == "test" and binding.reference in execution_references
        for binding in bindings.bindings
    ):
        raise JobConfigurationError("training tuning requires a separate test input")
    trial_request = replace(
        request,
        profile=ExecutionProfile.CLUSTER,
        tuning=None,
        algorithm_request=replace(
            algorithm, input_binding=InputBindingSet(eligible_bindings)
        ),
    )
    space = to_ray_param_space(parse_search_space_mapping(tuning.search_space))
    metric, mode = resolve_tune_objective(
        descriptor,
        trial_request,
        tuning.metric
        or ("loss" if not descriptor.registration.spec.tune_objectives else None),
        tuning.mode,
        search_paths=space,
    )
    resolution = resolution_context or InputResolutionContext()
    runner = PortableTuneRunner(
        descriptor,
        trial_request,
        TuneConfig(
            metric=metric,
            mode=mode,
            num_samples=tuning.num_samples,
            max_concurrent_trials=tuning.max_concurrent_trials,
            time_budget_s=tuning.time_budget_s,
        ),
        space,
        InputExecutionContext(
            {
                key: value
                for key, value in context.values.items()
                if key in execution_references
            }
        ),
        replace(
            resolution,
            values={
                key: value
                for key, value in resolution.values.items()
                if key in references
            },
        ),
        report_completion=True,
    )
    config = deep_thaw(descriptor.registration.spec.default_config)
    config.update(deep_thaw(algorithm.algorithm_config))
    ray_config = config.get("ray")
    storage = (
        ray_config.get("storage_path") if isinstance(ray_config, Mapping) else None
    )
    run_config = RunConfig(
        name=f"tributo-tuning-{uuid.uuid4().hex}",
        verbose=0,
        storage_path=_join_storage_path(storage, "tuning")
        if isinstance(storage, str) and storage
        else None,
    )
    with runtime_manager.open(request.profile) as session:
        if request.profile is ExecutionProfile.LOCAL:
            required_cpus = 1 + base_plan.runtime.num_cpus * request.worker_count
            if required_cpus > session.cluster_resources.get("CPU", 0):
                raise JobConfigurationError(
                    f"local training tuning requires {required_cpus:g} Ray CPUs "
                    "for one trial and its workers"
                )
            # Check other worker resources before handing the trial to Ray Tune.
            worker_resources = (
                request.resources_per_worker or distribution.resources_per_worker
            )
            runtime_manager.validate_resources(
                worker_resources,
                request.worker_count,
                cluster_resources=session.cluster_resources,
                nodes=ray.nodes(),
            )
        try:
            with _interrupt_training_on_sigint():
                results = runner.run(run_config=run_config)
        except (JobConfigurationError, TrainingTuningError):
            raise
        except Exception as exc:
            raise TrainingTuningError(
                f"training tuning failed ({type(exc).__name__})"
            ) from exc
        summary = _select_trial(
            (results[index] for index in range(len(results))), metric, mode, set(space)
        )
        selected = replace(
            request,
            tuning=None,
            algorithm_request=replace(
                algorithm,
                algorithm_config=apply_dot_overrides(config, summary["parameters"]),
            ),
        )
        yield selected, summary
