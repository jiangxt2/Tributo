"""Optional Tune stage for the existing formal training workflow."""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import ray
from ray.tune import RunConfig, TuneConfig

from tributo._common.immutable import deep_thaw
from tributo._common.ray_options import check_tune_budget
from tributo.algorithms.api import (
    AlgorithmOperation,
    ExecutionProfile,
    ExecutionRequest,
    InputBindingSet,
    ResolvedAlgorithmPlan,
)
from tributo.algorithms.core.runtime import RayRuntimeManager
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.exceptions import (
    JobConfigurationError,
    JobExecutionError,
    TrainingTuningError,
)
from tributo.training._tune_common import _join_storage_path
from tributo.training.config import apply_dot_overrides
from tributo.training.features.ray_preprocessing import RayPreprocessorState
from tributo.training.portable_tune import (
    PortableTuneRunner,
    resolve_tune_objective,
    select_completed_trial,
)
from tributo.training.registry import _registry
from tributo.training.tune_config import TuneSearchConfig, build_tune_components
from tributo.training.tune_space import parse_search_space_mapping, to_ray_param_space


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
    check_tune_budget(request.ray_options, tuning.model_dump(exclude_unset=True))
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
    automatic_tuning = descriptor.registration.spec.automatic_tuning
    if automatic_tuning == "unsupported":
        raise JobConfigurationError(
            f"automatic training tuning is not supported for {descriptor.name}"
        )
    bindings = algorithm.input_bindings
    if bindings.primary_role != "train":
        raise JobConfigurationError("training tuning requires the train input role")
    eligible_bindings = tuple(
        binding for binding in bindings.bindings if binding.name != "test"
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
    config = deep_thaw(descriptor.registration.spec.default_config)
    config.update(deep_thaw(algorithm.algorithm_config))
    component_config = TuneSearchConfig(
        metric=metric,
        mode=mode,
        scheduler=tuning.scheduler,
        search_alg=tuning.search_alg,
        progress_attr=tuning.progress_attr,
        scheduler_max_t=tuning.scheduler_max_t,
    )
    trial_request, scheduler, searcher = build_tune_components(
        trial_request, component_config, descriptor, config, frozenset(space)
    )
    resolution = resolution_context or InputResolutionContext()
    runner = PortableTuneRunner(
        descriptor,
        trial_request,
        TuneConfig(
            metric=metric,
            mode=mode,
            scheduler=scheduler,
            search_alg=searcher,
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
        progress_attr=tuning.progress_attr,
        report_completion=True,
    )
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
    with runtime_manager.open(
        request.profile,
        **(
            {"init_options": request.ray_options["init"]}
            if request.ray_options.get("init")
            else {}
        ),
    ) as session:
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
            results = runner.run(
                run_config=run_config,
                trainer_owns_workers=automatic_tuning == "trainer",
            )
        except (JobConfigurationError, TrainingTuningError):
            raise
        except Exception as exc:
            raise TrainingTuningError(
                f"training tuning failed ({type(exc).__name__})"
            ) from exc
        try:
            summary = select_completed_trial(
                (results[index] for index in range(len(results))),
                metric,
                mode,
                frozenset(space),
            )
        except JobExecutionError as exc:
            raise TrainingTuningError(
                "training tuning found no eligible trial"
            ) from exc
        selected = replace(
            request,
            ray_options={
                k: v
                for k, v in request.ray_options.items()
                if k not in {"tune", "init"}
            },
            tuning=None,
            algorithm_request=replace(
                algorithm,
                algorithm_config=apply_dot_overrides(config, summary["parameters"]),
            ),
        )
        yield selected, summary
