"""Tests for fit-only Tune execution of portable algorithm Wheels."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner
from ray import cloudpickle, tune
from ray.tune.experiment import Experiment
from ray.tune.integration import ray_train
from ray.tune.schedulers import (
    ASHAScheduler,
    HyperBandScheduler,
    PopulationBasedTraining,
    PopulationBasedTrainingReplay,
)
from ray.tune.search import ConcurrencyLimiter, Searcher
from ray.tune.search.search_generator import SearchGenerator
from ray.tune.utils.mock_trainable import MOCK_TRAINABLE_NAME, register_mock_trainable

from tests.algorithms.conftest import map_reduce_registration, request_for
from tributo.algorithms.api import (
    AlgorithmOperation,
    AlgorithmRequest,
    DistributedAlgorithmDescriptor,
    DistributionStrategy,
    ExecutionProfile,
    ExecutionRequest,
    FrameworkNativePolicy,
    WorkerResources,
)
from tributo.algorithms.builtin.lightgbm.lightgbm_descriptor import LIGHTGBM_DESCRIPTOR
from tributo.algorithms.builtin.tabular_torch.descriptor import (
    DNN_DESCRIPTOR,
    PU_DESCRIPTOR,
)
from tributo.algorithms.builtin.xgboost.descriptor import XGBOOST_DESCRIPTOR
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


@pytest.mark.parametrize(
    ("search_path", "defaults", "optional_sections"),
    [
        ("training.seed", {"training": {"seed": 0}}, None),
        ("model.feature_fraction_seed", {}, ("model",)),
    ],
    ids=["legacy", "declared-model-section"],
)
def test_tune_cli_uses_portable_request_and_input_contexts(
    tmp_path, search_path, defaults, optional_sections
) -> None:
    from tributo.cli import main

    config = tmp_path / "execution.json"
    config.write_text(
        json.dumps(
            {
                "algorithm": "external_map_reduce",
                "profile": "cluster",
                "worker_count": 2,
                "input": {
                    "ingestion": {
                        "source": {"type": "parquet", "path": "/data/input"},
                        "engine": "ray",
                    },
                    "features": ["feature"],
                    "label": "label",
                },
                "algorithm_config": {},
            }
        )
    )
    space = tmp_path / "space.json"
    space.write_text(
        json.dumps({"search_space": {search_path: {"type": "choice", "values": [3]}}})
    )
    with (
        patch(
            "tributo.training.registry._registry.distributed_descriptor"
        ) as descriptor,
        patch("tributo.training.portable_tune.PortableTuneRunner") as runner,
        patch("tributo.training.portable_tune.extract_best_params", return_value={}),
        patch("tributo.algorithms.core.RayRuntimeManager") as manager,
    ):
        descriptor.return_value.registration.spec.default_config = defaults
        descriptor.return_value.registration.implementation.tune_config_sections = (
            optional_sections
        )
        manager.return_value.open.return_value = MagicMock()
        result = CliRunner().invoke(
            main,
            [
                "tune",
                "run",
                "--config",
                str(config),
                "--space",
                str(space),
                "--output",
                "/tmp/out",
            ],
        )

    assert result.exit_code == 0, result.output
    descriptor.assert_called_once_with(
        "external_map_reduce", AlgorithmOperation.FIT, None
    )
    args = runner.call_args.args
    assert args[1].algorithm_request.algorithm == "external_map_reduce"
    assert isinstance(args[2], tune.TuneConfig)
    assert args[2].metric == "loss"
    assert set(args[3]) == {search_path}
    assert args[4].values == args[5].values
    assert "tributo.cli-input" in args[4].values
    runner.return_value.run.assert_called_once()
    run_config = runner.return_value.run.call_args.kwargs["run_config"]
    assert isinstance(run_config, tune.RunConfig)
    assert run_config.storage_path == "/tmp/out/trials"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param({"profile": "local"}, "cluster profile", id="local-profile"),
        pytest.param({"operation": "predict"}, "fit operation", id="non-fit"),
    ],
)
def test_tune_cli_rejects_unsupported_execution_before_ray(
    tmp_path, overrides, message
) -> None:
    from tributo.cli import main

    config = {
        "algorithm": "external_map_reduce",
        "profile": "cluster",
        "worker_count": 1,
        "input": {
            "ingestion": {
                "source": {"type": "parquet", "path": "/data/input"},
                "engine": "ray",
            },
            "features": ["feature"],
            "label": "label",
        },
        "algorithm_config": {},
        **overrides,
    }
    config_path = tmp_path / "execution.json"
    config_path.write_text(json.dumps(config))
    space_path = tmp_path / "space.json"
    space_path.write_text("{}")
    with patch("tributo.algorithms.core.RayRuntimeManager") as manager:
        result = CliRunner().invoke(
            main,
            [
                "tune",
                "run",
                "--config",
                str(config_path),
                "--space",
                str(space_path),
                "--output",
                "/tmp/out",
            ],
        )
    assert result.exit_code == 1
    assert message in result.output
    manager.assert_not_called()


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
    runner._search_keys = frozenset()
    return runner


@pytest.mark.parametrize(
    "strategy,override,max_concurrent,expected_concurrent,search_alg",
    [
        pytest.param(
            DistributionStrategy.RAY_MAP_REDUCE,
            False,
            None,
            None,
            None,
            id="core-declared",
        ),
        pytest.param(
            DistributionStrategy.RAY_MAP_REDUCE,
            True,
            3,
            3,
            None,
            id="core-requested-explicit-concurrency",
        ),
        pytest.param(
            DistributionStrategy.RAY_TRAIN_TORCH,
            False,
            None,
            1,
            None,
            id="torch-default-concurrency",
        ),
        pytest.param(
            DistributionStrategy.RAY_TRAIN_TORCH,
            True,
            1,
            1,
            None,
            id="torch-requested-single-trial",
        ),
        pytest.param(
            DistributionStrategy.RAY_TRAIN_TORCH,
            False,
            None,
            1,
            Searcher(),
            id="torch-searcher-default-concurrency",
        ),
        pytest.param(
            DistributionStrategy.RAY_TRAIN_TORCH,
            False,
            1,
            None,
            ConcurrencyLimiter(Searcher(), max_concurrent=1),
            id="torch-single-trial-limiter",
        ),
    ],
)
def test_tune_placement_and_concurrency_use_strategy(
    strategy: DistributionStrategy,
    override: bool,
    max_concurrent: int | None,
    expected_concurrent: int | None,
    search_alg: Searcher | SearchGenerator | None,
) -> None:
    declared = WorkerResources(num_cpus=1, memory_bytes=1024)
    requested = WorkerResources(num_cpus=2, memory_bytes=2048, custom={"worker": 1})
    runner = _runner_for_trainable()
    runner._descriptor = SimpleNamespace(
        registration=SimpleNamespace(
            distribution_spec=SimpleNamespace(
                strategy=strategy, resources_per_worker=declared
            )
        )
    )
    if override:
        runner._request = replace(runner._request, resources_per_worker=requested)
    config = tune.TuneConfig(
        metric="loss", max_concurrent_trials=max_concurrent, search_alg=search_alg
    )
    runner._ray_tune_config = config
    runner._ray_param_space = {}
    with (
        patch("ray.is_initialized", return_value=True),
        patch("ray.tune.with_resources") as with_resources,
        patch("tributo.training.portable_tune.Tuner") as tuner,
    ):
        runner.run(run_config=tune.RunConfig(storage_path="/tmp/tune-test"))

    selected = requested if override else declared
    bundle = {
        "CPU": selected.num_cpus,
        "memory": selected.memory_bytes,
        **selected.custom,
    }
    expected_bundles = (
        [{"CPU": 1}]
        if strategy is DistributionStrategy.RAY_TRAIN_TORCH
        else [{"CPU": 1}, bundle, bundle]
    )
    assert with_resources.call_args.args[1].bundles == expected_bundles
    snapshot = tuner.call_args.kwargs["tune_config"]
    assert snapshot is not config
    assert snapshot.max_concurrent_trials == expected_concurrent
    assert snapshot.search_alg is search_alg
    assert config.max_concurrent_trials == max_concurrent


@pytest.mark.parametrize(
    ("limit", "search_alg", "message"),
    [
        pytest.param(2, None, "max_concurrent_trials=1 or None", id="parallel"),
        pytest.param(0, None, "max_concurrent_trials=1 or None", id="unlimited"),
        pytest.param(
            None,
            ConcurrencyLimiter(Searcher(), max_concurrent=2),
            "requires ConcurrencyLimiter",
            id="parallel-limiter",
        ),
        pytest.param(
            1,
            SearchGenerator(Searcher()),
            "requires the default search algorithm or a Ray Searcher",
            id="search-algorithm-ignores-tune-limit",
        ),
    ],
)
def test_torch_tune_rejects_unbounded_concurrency_before_start(
    limit: int | None, search_alg: Searcher | SearchGenerator | None, message: str
) -> None:
    runner = _runner_for_trainable()
    runner._descriptor = SimpleNamespace(
        registration=SimpleNamespace(
            distribution_spec=SimpleNamespace(
                strategy=DistributionStrategy.RAY_TRAIN_TORCH
            )
        )
    )
    runner._ray_tune_config = tune.TuneConfig(
        metric="loss", max_concurrent_trials=limit, search_alg=search_alg
    )
    runner._ray_param_space = {}
    with (
        patch("ray.is_initialized", return_value=True),
        patch("tributo.training.portable_tune.Tuner") as tuner,
        pytest.raises(JobConfigurationError, match=message),
    ):
        runner.run(run_config=tune.RunConfig(storage_path="/tmp/tune-test"))

    tuner.assert_not_called()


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


def test_trial_sampling_preserves_other_declared_defaults(
    monkeypatch, tmp_path
) -> None:
    import tributo.algorithms
    import tributo.training.portable_tune as portable_tune
    from tributo.algorithms.api import DistributedAlgorithmDescriptor

    registration = map_reduce_registration()
    registration = replace(
        registration,
        spec=replace(
            registration.spec,
            capabilities=(Capability.TUNABLE,),
            default_config={"training": {"seed": 0, "epochs": 5}},
        ),
        implementation=replace(
            registration.implementation, allowed_config_keys=("training",)
        ),
    )
    descriptor = DistributedAlgorithmDescriptor(
        registration=registration,
        package_name="tests-portable-tune",
        package_version="1.0.0",
        tributo_version_spec=">=1,<2",
    )
    request = ExecutionRequest(
        algorithm_request=request_for("external_map_reduce", AlgorithmOperation.FIT),
        profile=ExecutionProfile.CLUSTER,
        worker_count=1,
    )
    seen = []

    class Dispatcher:
        def plan(self, trial_request, *_args):
            seen.append(trial_request.algorithm_request.algorithm_config)
            return SimpleNamespace(distribution_spec=None)

        def execute_plan(self, *_args):
            return SimpleNamespace(execution=SimpleNamespace(metrics={"loss": 0.5}))

    monkeypatch.setattr(tributo.algorithms, "build_algorithm_dispatcher", Dispatcher)
    monkeypatch.setattr(portable_tune, "_fit_only_plan", lambda plan: plan)
    monkeypatch.setattr(
        tune,
        "get_context",
        lambda: SimpleNamespace(get_trial_dir=lambda: str(tmp_path)),
    )
    monkeypatch.setattr(tune, "report", lambda *_args, **_kwargs: None)
    runner = PortableTuneRunner(
        descriptor,
        request,
        tune.TuneConfig(metric="loss"),
        {"training.seed": tune.grid_search([3])},
        InputExecutionContext({}),
        InputResolutionContext({}),
    )

    runner._trainable()({"training.seed": 3})

    assert seen[0]["training"] == {"seed": 3, "epochs": 5}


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


def test_native_tune_passes_ray_configuration_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import tributo.algorithms
    import tributo.training.portable_tune as portable_tune

    descriptor, request = _descriptor_and_request()
    space = {"learning_rate": tune.grid_search([0.1, 0.2])}
    searcher = Searcher()
    config = tune.TuneConfig(
        metric="loss", mode="min", num_samples=2, search_alg=searcher
    )
    run_config = tune.RunConfig(name="native", storage_path=str(tmp_path))
    runner = PortableTuneRunner(
        descriptor,
        request,
        config,
        space,
        InputExecutionContext({}),
        InputResolutionContext({}),
    )
    config.metric = "score"
    captured = {}
    reports = []
    result = object()

    class Dispatcher:
        def plan(self, *_args):
            return SimpleNamespace(distribution_spec=None)

        def execute_plan(self, *_args):
            return SimpleNamespace(execution=SimpleNamespace(metrics={"score": 0.7}))

    class Tuner:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            config.metric = "changed-after-snapshot"

        def fit(self):
            captured["trainable"]({"learning_rate": 0.2})
            return result

    monkeypatch.setattr(portable_tune.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(portable_tune, "Tuner", Tuner)
    monkeypatch.setattr(tributo.algorithms, "build_algorithm_dispatcher", Dispatcher)
    monkeypatch.setattr(portable_tune, "_fit_only_plan", lambda value: value)
    monkeypatch.setattr(
        tune,
        "get_context",
        lambda: SimpleNamespace(get_trial_dir=lambda: str(tmp_path)),
    )
    monkeypatch.setattr(
        tune, "report", lambda metrics, **_kwargs: reports.append(metrics)
    )
    assert runner.run(run_config=run_config) is result
    assert captured["param_space"] is space
    assert captured["tune_config"] is not config
    assert captured["tune_config"].metric == "score"
    assert captured["tune_config"].search_alg is searcher
    assert captured["run_config"] is run_config
    assert reports == [{"score": 0.7}]
    assert callable(cloudpickle.loads(cloudpickle.dumps(captured["trainable"])))


def test_native_tune_rejects_invalid_parameters_and_scheduler(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    descriptor, request = _descriptor_and_request()

    with pytest.raises(JobConfigurationError, match="does not support resuming"):
        PortableTuneRunner(
            descriptor,
            replace(request, resume_from="/checkpoint"),
            tune.TuneConfig(metric="loss"),
            {"learning_rate": tune.choice([0.1])},
            InputExecutionContext({}),
            InputResolutionContext({}),
        )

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
    with pytest.raises(JobConfigurationError, match="requires Ray TuneConfig"):
        make_runner(object())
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
    with pytest.raises(JobConfigurationError, match="scheduler object"):
        make_runner(tune.TuneConfig(metric="loss", scheduler="hyperband"))
    make_runner(
        tune.TuneConfig(metric="loss", scheduler=ASHAScheduler(time_attr="round")),
        progress_attr="round",
    )
    make_runner(tune.TuneConfig(metric="loss", scheduler=HyperBandScheduler()))

    config = tune.TuneConfig(metric="loss")
    runner = make_runner(config, progress_attr="round")
    policy = tmp_path / "pbt-policy.json"
    policy.write_text("", encoding="utf-8")
    monkeypatch.setattr("ray.is_initialized", lambda: True)
    monkeypatch.setattr(
        "tributo.training.portable_tune.Tuner",
        lambda **_kwargs: pytest.fail("unsupported scheduler reached Tuner"),
    )
    for scheduler in (
        "hyperband",
        HyperBandScheduler(),
        ASHAScheduler(),
        PopulationBasedTrainingReplay(str(policy)),
    ):
        config.scheduler = scheduler
        with pytest.raises(JobConfigurationError):
            runner.run(run_config=tune.RunConfig(storage_path=str(tmp_path)))


def test_native_tune_accepts_missing_optional_config_section() -> None:
    descriptor, request = _descriptor_and_request()
    descriptor = replace(
        descriptor,
        registration=replace(
            descriptor.registration,
            implementation=replace(
                descriptor.registration.implementation, tune_config_sections=("model",)
            ),
        ),
    )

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
    with pytest.raises(JobConfigurationError, match="not found"):
        make_runner({}, "misspelled.max_depth")
    with pytest.raises(JobConfigurationError, match="target is a mapping"):
        make_runner({}, "model")
    with pytest.raises(JobConfigurationError):
        make_runner({"model": 1}, "model.max_depth")
    with pytest.raises(JobConfigurationError, match="target is a mapping"):
        make_runner({"model": {"nested": {}}}, "model.nested")


@pytest.mark.parametrize("entry_point", ["cli", "sdk"])
def test_xgboost_tune_plans_sampled_model_section(
    tmp_path, monkeypatch, entry_point
) -> None:
    from contextlib import nullcontext

    from tributo.algorithms.core import AlgorithmDispatcher, RayRuntimeManager
    from tributo.cli import _algorithm_execution_inputs, main
    from tributo.config import AlgorithmExecutionConfig
    from tributo.training import portable_tune

    storage = str(tmp_path)
    config = {
        "algorithm": "xgboost",
        "profile": "cluster",
        "worker_count": 2,
        "input": {
            "ingestion": {
                "source": {"type": "parquet", "path": str(tmp_path / "input.parquet")},
                "engine": "ray",
            },
            "features": ["feature"],
            "label": "label",
        },
        "algorithm_config": {
            "data": {"label_col": "label"},
            "output": {"bundle_uri": str(tmp_path / "bundle")},
            "ray": {"storage_path": storage},
        },
    }
    plans = []

    def capture_plan(_dispatcher, plan, _context):
        plans.append(plan)
        return SimpleNamespace(execution=SimpleNamespace(metrics={"loss": 0.5}))

    sample = {"model.max_depth": 3}
    monkeypatch.setattr(AlgorithmDispatcher, "execute_plan", capture_plan)
    monkeypatch.setattr(
        tune, "get_context", lambda: SimpleNamespace(get_trial_dir=lambda: storage)
    )
    monkeypatch.setattr(tune, "report", lambda *_args, **_kwargs: None)
    if entry_point == "cli":
        config_path = tmp_path / "execution.json"
        config_path.write_text(json.dumps(config))
        space_path = tmp_path / "space.json"
        space_path.write_text(
            json.dumps(
                {"search_space": {"model.max_depth": {"type": "choice", "values": [3]}}}
            )
        )
        monkeypatch.setattr(RayRuntimeManager, "open", lambda *_args: nullcontext())
        monkeypatch.setattr(
            PortableTuneRunner,
            "run",
            lambda runner, **_kwargs: runner._trainable()(sample),
        )
        monkeypatch.setattr(portable_tune, "extract_best_params", lambda *_args: sample)
        result = CliRunner().invoke(
            main,
            [
                "tune",
                "run",
                "--config",
                str(config_path),
                "--space",
                str(space_path),
                "--output",
                storage,
            ],
        )
        assert result.exit_code == 0, result.output
    else:
        request, inputs, resolution = _algorithm_execution_inputs(
            AlgorithmExecutionConfig.model_validate(config)
        )
        runner = PortableTuneRunner(
            XGBOOST_DESCRIPTOR,
            request,
            tune.TuneConfig(metric="loss"),
            {"model.max_depth": tune.grid_search([3])},
            inputs,
            resolution,
        )
        runner._trainable()(sample)

    assert len(plans) == 1
    assert plans[0].resolution.algorithm == "xgboost"
    assert plans[0].algorithm_config["model"] == {"max_depth": 3}


@pytest.mark.parametrize(
    ("descriptor", "path"),
    [
        pytest.param(LIGHTGBM_DESCRIPTOR, "training.num_rounds", id="lightgbm"),
        pytest.param(XGBOOST_DESCRIPTOR, "training.num_rounds", id="xgboost"),
        pytest.param(DNN_DESCRIPTOR, "training.epochs", id="dnn"),
        pytest.param(PU_DESCRIPTOR, "training.epochs", id="pu"),
    ],
)
def test_builtin_tune_accepts_missing_training_section(
    descriptor: DistributedAlgorithmDescriptor, path: str
) -> None:
    request = ExecutionRequest(
        algorithm_request=request_for(descriptor.name, AlgorithmOperation.FIT),
        profile=ExecutionProfile.CLUSTER,
        worker_count=2,
    )
    PortableTuneRunner(
        descriptor,
        request,
        tune.TuneConfig(metric="loss"),
        {path: tune.grid_search([2, 3])},
        InputExecutionContext({}),
        InputResolutionContext({}),
    )


def test_searcher_cannot_add_undeclared_trial_parameters(tmp_path) -> None:
    class ExtraSearcher(Searcher):
        def suggest(self, trial_id):
            return {
                "learning_rate": 0.2,
                "output.bundle_uri": "/unexpected",
                "ray.num_workers": 9,
            }

    descriptor, request = _descriptor_and_request()
    space = {"learning_rate": tune.uniform(0.1, 0.3)}
    runner = PortableTuneRunner(
        descriptor,
        request,
        tune.TuneConfig(metric="loss"),
        space,
        InputExecutionContext({}),
        InputResolutionContext({}),
    )
    space["output.bundle_uri"] = "/modified-after-validation"
    register_mock_trainable()
    generator = SearchGenerator(ExtraSearcher())
    generator.add_configurations(
        Experiment(
            "guard",
            MOCK_TRAINABLE_NAME,
            config={"learning_rate": 0.1},
            storage_path=str(tmp_path),
        )
    )
    trial = generator.next_trial()
    assert trial is not None
    assert {"output.bundle_uri", "ray.num_workers"} <= trial.config.keys()
    with pytest.raises(JobConfigurationError, match="undeclared parameters") as error:
        runner._trainable()(trial.config)
    assert "output.bundle_uri" in str(error.value)
    assert "ray.num_workers" in str(error.value)
