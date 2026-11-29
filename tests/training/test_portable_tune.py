"""Tests for fit-only Tune execution of portable algorithm Wheels."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner
from ray import cloudpickle
from ray.tune.integration import ray_train

from tests.algorithms.conftest import map_reduce_registration, request_for
from tributo.algorithms.api import (
    AlgorithmOperation,
    AlgorithmRequest,
    DistributionStrategy,
    ExecutionProfile,
    ExecutionRequest,
    FrameworkNativePolicy,
    WorkerResources,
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


def test_tune_cli_uses_portable_request_and_input_contexts(tmp_path) -> None:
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
        json.dumps(
            {"search_space": {"training.seed": {"type": "choice", "values": [3]}}}
        )
    )
    with (
        patch(
            "tributo.training.registry._registry.distributed_descriptor"
        ) as descriptor,
        patch("tributo.training.portable_tune.PortableTuneRunner") as runner,
        patch("tributo.training.portable_tune.extract_best_params", return_value={}),
        patch("tributo.algorithms.core.RayRuntimeManager") as manager,
    ):
        descriptor.return_value.registration.spec.default_config = {
            "training": {"seed": 0}
        }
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
    assert args[4].values == args[5].values
    assert "tributo.cli-input" in args[4].values
    runner.return_value.run.assert_called_once()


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
    runner._tune_config = TuneSearchConfig(metric="loss", progress_attr="round")
    return runner


@pytest.mark.parametrize("override", [False, True], ids=["declared", "requested"])
def test_tune_placement_uses_effective_worker_resources(override: bool) -> None:
    declared = WorkerResources(num_cpus=1, memory_bytes=1024)
    requested = WorkerResources(num_cpus=2, memory_bytes=2048, custom={"worker": 1})
    runner = _runner_for_trainable()
    runner._descriptor = SimpleNamespace(
        registration=SimpleNamespace(
            distribution_spec=SimpleNamespace(resources_per_worker=declared)
        )
    )
    if override:
        runner._request = replace(runner._request, resources_per_worker=requested)
    runner._search_space = SearchSpaceSpec(parameters=())
    runner._search_alg = None
    runner._scheduler = None
    with (
        patch("ray.is_initialized", return_value=True),
        patch("ray.tune.with_resources") as with_resources,
        patch("tributo.training.portable_tune.Tuner"),
    ):
        runner.run(output_path="/tmp/tune-test")

    selected = requested if override else declared
    bundle = {
        "CPU": selected.num_cpus,
        "memory": selected.memory_bytes,
        **selected.custom,
    }
    assert with_resources.call_args.args[1].bundles == [{"CPU": 1}, bundle, bundle]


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
    from ray import tune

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
        TuneSearchConfig(metric="loss"),
        SearchSpaceSpec(parameters=()),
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


def test_portable_tune_requires_tunable_descriptor_and_cluster_profile() -> None:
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

    with pytest.raises(JobConfigurationError, match="does not support resuming"):
        PortableTuneRunner(
            distributed,
            replace(request, resume_from="/checkpoint"),
            TuneSearchConfig(metric="loss"),
            search_space,
            InputExecutionContext({}),
            InputResolutionContext({}),
        )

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
