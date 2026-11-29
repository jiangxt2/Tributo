"""Tests for fit-only Tune execution of portable algorithm Wheels."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from ray import cloudpickle, tune
from ray.tune.integration import ray_train
from ray.tune.schedulers import (
    ASHAScheduler,
    HyperBandScheduler,
    PopulationBasedTraining,
)

from tests.algorithms.conftest import map_reduce_registration, request_for
from tributo.algorithms.api import (
    AlgorithmOperation,
    AlgorithmRequest,
    DistributionStrategy,
    ExecutionProfile,
    ExecutionRequest,
    FrameworkNativePolicy,
)
from tributo.algorithms.core import AlgorithmPlanner, AlgorithmRegistrationRegistry
from tributo.algorithms.input import FakeInputResolver
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.exceptions import JobConfigurationError, JobExecutionError
from tributo.training.algorithm_spec import Capability
from tributo.training.portable_tune import (
    PortableTuneRunner,
    _fit_only_plan,
    _IntermediateReportCallback,
    _trial_checkpoint_enabled,
    _trial_reporter,
    _trial_request,
)
from tributo.training.tune_config import TuneSearchConfig
from tributo.training.tune_space import SearchParamSpec, SearchSpaceSpec


def _resolved_plan():
    registration = map_reduce_registration()
    registry = AlgorithmRegistrationRegistry()
    registry.register(registration)
    resolver = FakeInputResolver()
    planner = AlgorithmPlanner(registry, {resolver.resolver_id: resolver})
    return planner.plan(
        ExecutionRequest(
            algorithm_request=request_for(
                "external_map_reduce", AlgorithmOperation.FIT
            ),
            profile=ExecutionProfile.CLUSTER,
            worker_count=2,
        )
    )


def _runner_for_trainable() -> PortableTuneRunner:
    runner = object.__new__(PortableTuneRunner)
    runner._request = ExecutionRequest(
        algorithm_request=request_for("external_map_reduce", AlgorithmOperation.FIT),
        profile=ExecutionProfile.CLUSTER,
        worker_count=2,
    )
    runner._input_context = InputExecutionContext({})
    runner._resolution_context = InputResolutionContext({})
    runner._metric_name = "loss"
    runner._progress_attr = "round"
    return runner


def test_fit_only_plan_rebinds_runtime_digest_and_disables_output_contract() -> None:
    plan = _fit_only_plan(_resolved_plan())
    assert plan.distribution_spec is not None
    assert plan.distribution_spec.result_policy.value == "fit_only"
    assert plan.runtime.distribution_digest == plan.distribution_spec.digest
    assert plan.contract_bindings is None
    plan.validate_integrity()


def test_trial_request_applies_only_sampled_config_and_isolates_checkpoint() -> None:
    base = ExecutionRequest(
        algorithm_request=AlgorithmRequest(
            algorithm="external",
            operation=AlgorithmOperation.FIT,
            input_binding=request_for("external", AlgorithmOperation.FIT).input_binding,
            algorithm_config={
                "learning_rate": 0.1,
                "runtime": {"checkpoint_dir": "/old"},
            },
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=2,
        resume_from="/resume",
    )
    trial = _trial_request(
        base,
        {"learning_rate": 0.2},
        checkpoint_dir="/trial/checkpoint",
    )
    assert trial.resume_from is None
    assert trial.algorithm_request.algorithm_config["learning_rate"] == 0.2
    assert trial.algorithm_request.algorithm_config["runtime"] == {
        "checkpoint_dir": "/trial/checkpoint"
    }


def test_torch_tune_trial_is_metric_only() -> None:
    torch_plan = SimpleNamespace(
        distribution_spec=SimpleNamespace(strategy=DistributionStrategy.RAY_TRAIN_TORCH)
    )
    assert not _trial_checkpoint_enabled(torch_plan)
    assert _trial_checkpoint_enabled(_resolved_plan())


def test_intermediate_report_uses_objective_and_actual_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forwarded = []
    monkeypatch.setattr(ray_train, "_in_tune_session", lambda: True)
    queue = SimpleNamespace(put=forwarded.append)
    monkeypatch.setattr(
        ray_train,
        "get_session",
        lambda: SimpleNamespace(_get_or_create_inter_actor_queue=lambda: queue),
    )
    callback = _IntermediateReportCallback("loss", "round")
    training = {"_tributo_xgboost_recovery": {"phase": "training"}}
    callback.after_report(None, [{"loss": 0.9, "round": 0, **training}], object())
    callback.after_report(None, [{"loss": 0.8, "round": 2, **training}], None)
    callback.after_report(None, [{"loss": 0.7, "round": 5, **training}], None)
    callback.after_report(None, [{"loss": 0.7, "round": 5, **training}], None)
    callback.after_report(None, [{"round": 6, **training}], None)
    callback.after_report(None, [{"loss": 0.4, "round": 5}], None)
    callback.after_report(
        None,
        [{"loss": 0.3, "round": 6, "_tributo_xgboost_recovery": {"phase": "final"}}],
        None,
    )
    assert forwarded == [
        {"loss": 0.9, "round": 0},
        {"loss": 0.8, "round": 2},
        {"loss": 0.7, "round": 5},
    ]
    with pytest.raises(JobExecutionError, match="must be finite"):
        callback.after_report(
            None, [{"loss": 0.6, "round": float("nan"), **training}], None
        )
    with pytest.raises(JobExecutionError, match="missing progress attribute 'round'"):
        callback.after_report(None, [{"loss": 0.6, **training}], None)


def test_trainable_can_be_serialized_for_ray_tune() -> None:
    assert callable(
        cloudpickle.loads(cloudpickle.dumps(_runner_for_trainable()._trainable()))
    )


def _framework_distribution(framework: str) -> SimpleNamespace:
    return SimpleNamespace(
        strategy=DistributionStrategy.FRAMEWORK_NATIVE,
        policy=FrameworkNativePolicy(
            framework=framework, evidence_collector_ref="tests.example:collect"
        ),
    )


_REPORTER = object()


@pytest.mark.parametrize(
    ("distribution", "expected_reporter"),
    [
        pytest.param(
            map_reduce_registration().distribution_spec, None, id="non-framework"
        ),
        pytest.param(_framework_distribution("xgboost-rabit"), _REPORTER, id="xgboost"),
        pytest.param(
            _framework_distribution("other-framework"), None, id="other-framework"
        ),
    ],
)
def test_trainable_only_attaches_reporter_for_supported_framework(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    distribution: object,
    expected_reporter: object,
) -> None:
    from ray import tune

    import tributo.algorithms
    import tributo.training.portable_tune as portable_tune

    plan = SimpleNamespace(distribution_spec=distribution)

    class Dispatcher:
        def plan(self, *_args):
            return plan

        def execute_plan(self, *_args):
            assert _trial_reporter.get() is expected_reporter
            return SimpleNamespace(execution=SimpleNamespace(metrics={"loss": 0.3}))

    monkeypatch.setattr(tributo.algorithms, "build_algorithm_dispatcher", Dispatcher)
    monkeypatch.setattr(portable_tune, "_fit_only_plan", lambda value: value)
    monkeypatch.setattr(
        portable_tune, "_IntermediateReportCallback", lambda *_args: _REPORTER
    )
    monkeypatch.setattr(
        tune,
        "get_context",
        lambda: SimpleNamespace(get_trial_dir=lambda: str(tmp_path)),
    )
    reports = []
    monkeypatch.setattr(
        tune, "report", lambda values, **_kwargs: reports.append(values)
    )
    _runner_for_trainable()._trainable()({})
    assert reports == [{"loss": 0.3}]
    assert _trial_reporter.get() is None


def _descriptor_and_request():
    registration = map_reduce_registration()
    descriptor = registration.spec
    from tributo.algorithms.api import DistributedAlgorithmDescriptor

    distributed = DistributedAlgorithmDescriptor(
        package_name="tests-portable-tune",
        package_version="1.0.0",
        tributo_version_spec=">=1,<2",
        registration=replace(
            registration,
            spec=replace(
                descriptor,
                capabilities=(*descriptor.capabilities, Capability.TUNABLE),
            ),
        ),
    )
    request = ExecutionRequest(
        algorithm_request=request_for("external_map_reduce", AlgorithmOperation.FIT),
        profile=ExecutionProfile.CLUSTER,
        worker_count=2,
    )
    return distributed, request


def test_portable_tune_requires_tunable_descriptor_and_cluster_profile() -> None:
    distributed, request = _descriptor_and_request()
    search_space = SearchSpaceSpec(
        parameters=(
            SearchParamSpec(
                path="learning_rate", kind="uniform", lower=0.01, upper=0.1
            ),
        )
    )

    def make_runner(config: TuneSearchConfig) -> PortableTuneRunner:
        return PortableTuneRunner(
            distributed,
            request,
            config,
            search_space,
            InputExecutionContext({}),
            InputResolutionContext({}),
        )

    assert make_runner(TuneSearchConfig(metric="loss", num_samples=1)) is not None

    configured = make_runner(
        TuneSearchConfig(
            metric="loss", scheduler="asha", progress_attr="round", scheduler_max_t=200
        )
    )
    assert configured._scheduler._time_attr == "round"
    assert configured._scheduler._max_t == 200
    assert configured._scheduler.set_search_properties("loss", "min")

    with pytest.raises(JobConfigurationError, match="requires scheduler_max_t"):
        make_runner(
            TuneSearchConfig(metric="loss", scheduler="asha", progress_attr="round")
        )

    legacy_asha = make_runner(TuneSearchConfig(metric="loss", scheduler="asha"))
    assert legacy_asha._scheduler._time_attr == "training_iteration"
    assert legacy_asha._scheduler._max_t == 100

    fifo = make_runner(
        TuneSearchConfig(metric="loss", scheduler="fifo", progress_attr="round")
    )
    assert fifo._scheduler.set_search_properties("loss", "min")

    with pytest.raises(JobConfigurationError, match="do not support HyperBand"):
        make_runner(
            TuneSearchConfig(
                metric="loss", scheduler="hyperband", progress_attr="round"
            )
        )

    legacy_hyperband = make_runner(
        TuneSearchConfig(metric="loss", scheduler="hyperband")
    )
    assert legacy_hyperband._scheduler._time_attr == "training_iteration"
    assert legacy_hyperband._scheduler.set_search_properties("loss", "min")


def test_native_tune_passes_ray_configuration_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import tributo.training.portable_tune as portable_tune

    descriptor, request = _descriptor_and_request()
    space = {"learning_rate": tune.grid_search([0.1, 0.2])}
    config = tune.TuneConfig(metric="loss", mode="min", num_samples=2)
    run_config = tune.RunConfig(name="native", storage_path=str(tmp_path))
    runner = PortableTuneRunner(
        descriptor,
        request,
        config,
        space,
        InputExecutionContext({}),
        InputResolutionContext({}),
    )
    captured = {}
    result = object()

    class Tuner:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def fit(self):
            return result

    monkeypatch.setattr(portable_tune.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(portable_tune, "Tuner", Tuner)
    assert runner.run(run_config=run_config) is result
    assert captured["param_space"] is space
    assert captured["tune_config"] is config
    assert captured["run_config"] is run_config
    assert callable(cloudpickle.loads(cloudpickle.dumps(captured["trainable"])))


def test_native_tune_rejects_invalid_parameters_and_scheduler() -> None:
    descriptor, request = _descriptor_and_request()

    def make_runner(config, space=None, progress_attr=None):
        return PortableTuneRunner(
            descriptor,
            request,
            config,
            space or {"learning_rate": tune.choice([0.1])},
            InputExecutionContext({}),
            InputResolutionContext({}),
            progress_attr=progress_attr,
        )

    with pytest.raises(JobConfigurationError, match="target metric"):
        make_runner(tune.TuneConfig())
    for path in ("data.source", "output", "ray", "ray.num_workers"):
        with pytest.raises(JobConfigurationError):
            make_runner(tune.TuneConfig(metric="loss"), {path: tune.choice([1])})
    with pytest.raises(JobConfigurationError, match="flat dot-path"):
        make_runner(tune.TuneConfig(metric="loss"), {"model": {"depth": 1}})
    with pytest.raises(JobConfigurationError, match="do not support HyperBand"):
        make_runner(
            tune.TuneConfig(metric="loss", scheduler=HyperBandScheduler()),
            progress_attr="round",
        )
    with pytest.raises(JobConfigurationError, match="time_attr must match"):
        make_runner(
            tune.TuneConfig(metric="loss", scheduler=ASHAScheduler()),
            progress_attr="round",
        )
    with pytest.raises(JobConfigurationError, match="PopulationBasedTraining"):
        make_runner(
            tune.TuneConfig(
                metric="loss",
                scheduler=PopulationBasedTraining(hyperparam_mutations={"x": [1]}),
            )
        )
    make_runner(
        tune.TuneConfig(metric="loss", scheduler=ASHAScheduler(time_attr="round")),
        progress_attr="round",
    )


def test_native_tune_accepts_missing_optional_config_section() -> None:
    descriptor, request = _descriptor_and_request()

    def make_runner(config: dict, path: str) -> PortableTuneRunner:
        return PortableTuneRunner(
            descriptor,
            replace(
                request,
                algorithm_request=replace(
                    request.algorithm_request, algorithm_config=config
                ),
            ),
            tune.TuneConfig(metric="loss"),
            {path: tune.grid_search([2, 3])},
            InputExecutionContext({}),
            InputResolutionContext({}),
        )

    make_runner({}, "model.max_depth")
    with pytest.raises(JobConfigurationError):
        make_runner({"model": 1}, "model.max_depth")
    with pytest.raises(JobConfigurationError, match="target is a mapping"):
        make_runner({"model": {"nested": {}}}, "model.nested")
