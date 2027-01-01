"""Tests for fit-only Tune execution of portable algorithm Wheels."""

from __future__ import annotations

import json
import os
import signal
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
    AlgorithmConfigurationError,
    AlgorithmOperation,
    AlgorithmRequest,
    DistributedAlgorithmDescriptor,
    DistributionStrategy,
    ExecutionProfile,
    ExecutionRequest,
    FrameworkNativePolicy,
    InputBinding,
    InputBindingSet,
    ResultPolicy,
    WorkerRange,
    WorkerResources,
)
from tributo.algorithms.builtin.classical import (
    KMEANS_DESCRIPTOR,
    LINEAR_REGRESSION_DESCRIPTOR,
    LOGISTIC_REGRESSION_DESCRIPTOR,
)
from tributo.algorithms.builtin.lightgbm.lightgbm_descriptor import LIGHTGBM_DESCRIPTOR
from tributo.algorithms.builtin.tabular_torch.descriptor import (
    DNN_DESCRIPTOR,
    DNN_REGRESSION_DESCRIPTOR,
    PU_DESCRIPTOR,
)
from tributo.algorithms.builtin.xgboost.descriptor import XGBOOST_DESCRIPTOR
from tributo.algorithms.core import AlgorithmPlanner, AlgorithmRegistrationRegistry
from tributo.algorithms.input import FakeInputResolver
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.data import IngestionRequest
from tributo.exceptions import JobConfigurationError, JobExecutionError
from tributo.integrations.algorithm_inputs import (
    IngestionInputInvocation,
    IngestionInputResolver,
)
from tributo.training import TrainingTuningConfig
from tributo.training.algorithm_spec import Capability, TuneObjective
from tributo.training.portable_tune import (
    _TRAINING_COMPLETED,
    PortableTuneRunner,
    _IntermediateReportCallback,
    _reject_partial_search_on_interrupt,
    _RoundReportCallback,
    _trial_checkpoint_enabled,
    _trial_reporter,
    _trial_request,
    select_completed_trial,
)
from tributo.training.tune_config import TuneSearchConfig, build_portable_scheduler


@pytest.mark.parametrize(
    ("profile", "failure"),
    [
        pytest.param("cluster", None, id="attached-legacy-input"),
        pytest.param("local", None, id="owned-named-inputs"),
        pytest.param("cluster", "no eligible", id="no-winner"),
        pytest.param("cluster", "FileNotFoundError", id="file-write-failed"),
    ],
)
def test_tune_cli_uses_portable_request_and_input_contexts(
    tmp_path, profile, failure
) -> None:
    from tributo.cli import main

    config = tmp_path / "execution.json"
    config.write_text(
        json.dumps(
            {
                "algorithm": "external_map_reduce",
                "profile": profile,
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
    expected_roles = {"train"}
    master_args = []
    if profile == "local":
        payload = json.loads(config.read_text())
        payload.pop("profile")
        train = payload.pop("input")
        payload["inputs"] = {
            "train": train,
            **{
                role: {
                    **train,
                    "ingestion": {
                        "source": {"type": "parquet", "path": f"/data/{role}"},
                        "engine": "ray",
                    },
                }
                for role in ("val", "test")
            },
        }
        config.write_text(json.dumps(payload))
        expected_roles.add("val")
        master_args = ["--master", "local"]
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
        patch("tributo.algorithms.core.RayRuntimeManager") as manager,
        patch("ray.nodes", return_value=[]),
    ):
        descriptor.return_value.registration.spec.default_config = {
            "training": {"seed": 0}
        }
        descriptor.return_value.registration.implementation.tune_config_sections = None
        descriptor.return_value.registration.spec.tune_objectives = ()
        manager.return_value.open.return_value.__enter__.return_value.cluster_resources = {
            "CPU": 6
        }
        descriptor.return_value.registration.distribution_spec.resources_per_worker = (
            WorkerResources(num_cpus=1)
        )
        runner.return_value.run.return_value = [
            tune.Result(
                metrics={
                    "loss": 0.2,
                    "done": True,
                    _TRAINING_COMPLETED: True,
                    "config": {"training.seed": 3},
                },
                error=None,
                path=str(tmp_path),
                checkpoint=None,
            )
        ]
        if failure == "no eligible":
            runner.return_value.run.return_value = []
        directory = tmp_path / "missing" if failure == "FileNotFoundError" else tmp_path
        best = directory / "best.json"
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
                "--best-params-out",
                str(best),
                "--json",
                *master_args,
            ],
        )

    if failure is not None:
        assert result.exit_code == 1
        assert failure in result.stderr
        assert not result.stdout
        assert not best.exists()
        return
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "parameters": {"training.seed": 3},
        "objective_value": 0.2,
        "metric": "loss",
        "mode": "min",
    }
    assert json.loads(best.read_text()) == {"training.seed": 3}
    manager.return_value.open.assert_called_once_with(ExecutionProfile(profile))
    assert runner.call_args.args[1].profile is ExecutionProfile.CLUSTER
    descriptor.assert_called_once_with(
        "external_map_reduce", AlgorithmOperation.FIT, None
    )
    args = runner.call_args.args
    assert args[1].algorithm_request.algorithm == "external_map_reduce"
    assert isinstance(args[2], tune.TuneConfig)
    assert args[2].metric == "loss"
    assert set(args[3]) == {"training.seed"}
    assert args[4].values == args[5].values
    assert {
        binding.name for binding in args[1].algorithm_request.input_bindings.bindings
    } == (expected_roles)
    assert len(args[4].values) == len(expected_roles)
    assert "tributo.cli-input" in args[4].values
    runner.return_value.run.assert_called_once()
    run_config = runner.return_value.run.call_args.kwargs["run_config"]
    assert isinstance(run_config, tune.RunConfig)
    assert run_config.storage_path == "/tmp/out/trials"


def test_select_completed_trial_ignores_better_ineligible_reports(tmp_path) -> None:
    def trial(value, seed, *, completed=True, done=True, error=None):
        return tune.Result(
            metrics={
                "loss": value,
                _TRAINING_COMPLETED: completed,
                "done": done,
                "trial_id": str(seed),
                "config": {"training.seed": seed},
            },
            path=str(tmp_path),
            checkpoint=None,
            error=error,
        )

    ineligible = [
        trial(0.0, 1, completed=False),
        trial(0.0, 2, done=False),
        trial(0.0, 3, error=RuntimeError("failed")),
        trial(float("-inf"), 4),
    ]
    paths = frozenset({"training.seed"})
    assert select_completed_trial(
        [*ineligible, trial(0.3, 5), trial(0.2, 6)], "loss", "min", paths
    ) == {
        "parameters": {"training.seed": 6},
        "metric": "loss",
        "mode": "min",
        "objective_value": 0.2,
        "trial_id": "6",
    }
    with pytest.raises(JobExecutionError, match="no eligible"):
        select_completed_trial(ineligible, "loss", "min", paths)


def test_interrupt_aborts_strict_search_and_restores_signal_handler() -> None:
    original_handler = signal.getsignal(signal.SIGINT)
    previous_setting = os.environ.get("TUNE_DISABLE_SIGINT_HANDLER")
    with pytest.raises(JobExecutionError, match="Tune search was interrupted"):
        with _reject_partial_search_on_interrupt():
            signal.raise_signal(signal.SIGINT)
    assert signal.getsignal(signal.SIGINT) == original_handler
    assert os.environ.get("TUNE_DISABLE_SIGINT_HANDLER") == previous_setting


@pytest.mark.parametrize(
    ("descriptor", "metric", "progress_attr", "effective_config", "max_steps"),
    [
        pytest.param(
            DNN_DESCRIPTOR,
            "train_loss",
            "epoch",
            {"training": {"epochs": 3}},
            3,
            id="dnn",
        ),
        pytest.param(
            PU_DESCRIPTOR,
            "train_loss",
            "epoch",
            {"training": {"epochs": 4}},
            4,
            id="pu",
        ),
        pytest.param(KMEANS_DESCRIPTOR, "inertia", "round", {}, 100, id="kmeans"),
        pytest.param(
            KMEANS_DESCRIPTOR,
            "inertia",
            "round",
            {"max_iter": 101},
            101,
            id="kmeans-limit",
        ),
        pytest.param(
            LOGISTIC_REGRESSION_DESCRIPTOR,
            "loss",
            "round",
            {"max_iter": 50},
            50,
            id="logistic-limit",
        ),
        pytest.param(
            LINEAR_REGRESSION_DESCRIPTOR, "loss", "round", {}, 200, id="linear"
        ),
        pytest.param(
            LOGISTIC_REGRESSION_DESCRIPTOR, "loss", "round", {}, 200, id="logistic"
        ),
        pytest.param(
            XGBOOST_DESCRIPTOR,
            "validation-logloss",
            "training_rounds",
            {
                "model": {"objective": "binary:logistic"},
                "training": {"num_rounds": 8, "checkpoint_interval_rounds": 2},
            },
            8,
            id="xgboost",
        ),
    ],
)
def test_portable_asha_uses_reporting_declarations_without_algorithm_names(
    descriptor, metric, progress_attr, effective_config, max_steps
) -> None:
    registration = descriptor.registration
    renamed = replace(
        descriptor,
        registration=replace(
            registration, spec=replace(registration.spec, name="external_reporter")
        ),
    )
    config = TuneSearchConfig(
        metric=metric, scheduler="asha", progress_attr=progress_attr
    )
    with patch("ray.tune.schedulers.ASHAScheduler") as scheduler:
        result = build_portable_scheduler(
            config, renamed, effective_config, frozenset()
        )
    assert result is scheduler.return_value
    scheduler.assert_called_once_with(
        time_attr=progress_attr, max_t=max_steps, stop_last_trials=False
    )


@pytest.mark.parametrize(
    ("descriptor", "default"),
    [
        (LINEAR_REGRESSION_DESCRIPTOR, 200),
        (LOGISTIC_REGRESSION_DESCRIPTOR, 200),
        (KMEANS_DESCRIPTOR, 100),
    ],
    ids=["linear", "logistic", "kmeans"],
)
def test_iteration_limit_is_scoped_to_the_request_and_trial(
    tmp_path: Path, descriptor, default: int
) -> None:
    from tests.training.jobs.tune_objectives_gate_job import Case, configuration
    from tributo.algorithms import build_algorithm_dispatcher
    from tributo.cli import _algorithm_execution_inputs

    case = Case(descriptor.name, "max_iter", (1, default + 1))
    config = configuration(case, tmp_path, tmp_path / "input")
    request, inputs, resolution = _algorithm_execution_inputs(config)
    dispatcher = build_algorithm_dispatcher()
    for limit in case.candidates:
        trial = _trial_request(
            request, {"max_iter": limit}, checkpoint_dir=str(tmp_path / "checkpoint")
        )
        plan = dispatcher.plan(trial, resolution, fit_only=True)
        plan.validate_integrity()
        assert plan.distribution_spec.policy.max_rounds == limit
        assert plan.distribution_spec.result_policy is ResultPolicy.FIT_ONLY
    assert (
        dispatcher.plan(request, resolution).distribution_spec.policy.max_rounds
        == default
    )
    with pytest.raises(JobConfigurationError, match="fixed max_iter"):
        PortableTuneRunner(
            descriptor,
            request,
            tune.TuneConfig(scheduler=ASHAScheduler()),
            {"max_iter": tune.grid_search(list(case.candidates))},
            inputs,
            resolution,
        )


def test_asha_requires_a_fixed_multi_round_budget(tmp_path: Path) -> None:
    from tests.training.jobs.tune_objectives_gate_job import Case, configuration
    from tributo.cli import _algorithm_execution_inputs

    config = TuneSearchConfig(metric="loss", scheduler="asha", progress_attr="round")
    with pytest.raises(JobConfigurationError, match="before training completes"):
        build_portable_scheduler(
            config, LINEAR_REGRESSION_DESCRIPTOR, {"max_iter": 1}, frozenset()
        )
    with pytest.raises(JobConfigurationError, match="cannot vary"):
        build_portable_scheduler(
            config, LINEAR_REGRESSION_DESCRIPTOR, {}, frozenset({"max_iter"})
        )
    case = Case("linear_regression", "learning_rate", (0.01, 0.1))
    execution = configuration(case, tmp_path, tmp_path / "input")
    execution.algorithm_config["max_iter"] = 1
    request, inputs, resolution = _algorithm_execution_inputs(execution)
    with pytest.raises(JobConfigurationError, match="at least two rounds"):
        PortableTuneRunner(
            LINEAR_REGRESSION_DESCRIPTOR,
            request,
            tune.TuneConfig(scheduler=ASHAScheduler(time_attr="round")),
            {"learning_rate": tune.grid_search(list(case.candidates))},
            inputs,
            resolution,
            progress_attr="round",
        )


def test_portable_asha_requires_a_reporting_declaration() -> None:
    registration = DNN_DESCRIPTOR.registration
    descriptor = replace(
        DNN_DESCRIPTOR,
        registration=replace(
            registration,
            spec=replace(registration.spec, tune_intermediate_reporting=None),
        ),
    )
    config = TuneSearchConfig(
        metric="train_loss", scheduler="asha", progress_attr="epoch"
    )
    with pytest.raises(JobConfigurationError, match="before training completes"):
        build_portable_scheduler(
            config, descriptor, {"training": {"epochs": 3}}, frozenset()
        )


@pytest.mark.parametrize("first_report", [0, 4, 5])
def test_portable_asha_requires_xgboost_to_report_before_early_stopping(
    first_report,
) -> None:
    config = TuneSearchConfig(
        metric="validation-logloss", scheduler="asha", progress_attr="training_rounds"
    )
    training = {
        "num_rounds": 5,
        "checkpoint_interval_rounds": first_report,
        "early_stopping_rounds": 3,
    }
    with pytest.raises(JobConfigurationError, match="before training completes"):
        build_portable_scheduler(
            config,
            XGBOOST_DESCRIPTOR,
            {"model": {"objective": "binary:logistic"}, "training": training},
            frozenset(),
        )


@pytest.mark.parametrize(
    ("metric", "paths", "message"),
    [
        pytest.param(
            "val_loss", frozenset(), "before training completes", id="final-only"
        ),
        pytest.param(
            "train_loss",
            frozenset({"training.epochs"}),
            "control reporting",
            id="varied-epochs",
        ),
    ],
)
def test_portable_asha_rejects_unproven_intermediate_objectives(
    metric: str, paths: frozenset[str], message: str
) -> None:
    config = TuneSearchConfig(metric=metric, scheduler="asha", progress_attr="epoch")
    with pytest.raises(JobConfigurationError, match=message):
        build_portable_scheduler(
            config, DNN_DESCRIPTOR, {"training": {"epochs": 3}}, paths
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param({"resume_from": "/checkpoint"}, "cannot resume", id="resume"),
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


def _resolved_plan(*, fit_only: bool = False):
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
        ),
        fit_only=fit_only,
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
    "strategy,override,max_concurrent,expected_concurrent,search_alg,trainer_owns_workers",
    [
        pytest.param(
            DistributionStrategy.RAY_MAP_REDUCE,
            False,
            None,
            None,
            None,
            False,
            id="core-declared",
        ),
        pytest.param(
            DistributionStrategy.RAY_MAP_REDUCE,
            True,
            3,
            3,
            None,
            False,
            id="core-requested-explicit-concurrency",
        ),
        pytest.param(
            DistributionStrategy.RAY_TRAIN_TORCH,
            False,
            None,
            1,
            None,
            False,
            id="torch-default-concurrency",
        ),
        pytest.param(
            DistributionStrategy.RAY_TRAIN_TORCH,
            True,
            1,
            1,
            None,
            False,
            id="torch-requested-single-trial",
        ),
        pytest.param(
            DistributionStrategy.RAY_TRAIN_TORCH,
            False,
            None,
            1,
            Searcher(),
            False,
            id="torch-searcher-default-concurrency",
        ),
        pytest.param(
            DistributionStrategy.RAY_TRAIN_TORCH,
            False,
            1,
            None,
            ConcurrencyLimiter(Searcher(), max_concurrent=1),
            False,
            id="torch-single-trial-limiter",
        ),
        pytest.param(
            DistributionStrategy.FRAMEWORK_NATIVE,
            True,
            None,
            1,
            None,
            True,
            id="xgboost-automatic-leaves-workers-to-ray-train",
        ),
        pytest.param(
            DistributionStrategy.FRAMEWORK_NATIVE,
            True,
            2,
            2,
            None,
            False,
            id="xgboost-standalone-preserves-parallel-trials",
        ),
    ],
)
def test_tune_placement_and_concurrency_use_strategy(
    strategy: DistributionStrategy,
    override: bool,
    max_concurrent: int | None,
    expected_concurrent: int | None,
    search_alg: Searcher | SearchGenerator | None,
    trainer_owns_workers: bool,
) -> None:
    declared = WorkerResources(num_cpus=1, memory_bytes=1024)
    requested = WorkerResources(num_cpus=2, memory_bytes=2048, custom={"worker": 1})
    runner = _runner_for_trainable()
    runner._descriptor = SimpleNamespace(
        registration=SimpleNamespace(
            spec=map_reduce_registration().spec,
            distribution_spec=SimpleNamespace(
                strategy=strategy,
                resources_per_worker=declared,
                policy=FrameworkNativePolicy(
                    framework="xgboost-rabit",
                    evidence_collector_ref="tests.example:collect",
                )
                if strategy is DistributionStrategy.FRAMEWORK_NATIVE
                else None,
            ),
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
        runner.run(
            run_config=tune.RunConfig(storage_path="/tmp/tune-test"),
            trainer_owns_workers=trainer_owns_workers,
        )

    selected = requested if override else declared
    bundle = {
        "CPU": selected.num_cpus,
        "memory": selected.memory_bytes,
        **selected.custom,
    }
    expected_bundles = (
        [{"CPU": 1}]
        if strategy is DistributionStrategy.RAY_TRAIN_TORCH or trainer_owns_workers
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
@pytest.mark.parametrize("trainer", ["torch", "xgboost"])
def test_ray_train_tune_rejects_unbounded_concurrency_before_start(
    limit: int | None,
    search_alg: Searcher | SearchGenerator | None,
    message: str,
    trainer: str,
) -> None:
    runner = _runner_for_trainable()
    runner._descriptor = SimpleNamespace(
        registration=SimpleNamespace(
            spec=map_reduce_registration().spec,
            distribution_spec=(
                SimpleNamespace(strategy=DistributionStrategy.RAY_TRAIN_TORCH)
                if trainer == "torch"
                else _framework_distribution("xgboost-rabit")
            ),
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
        runner.run(
            run_config=tune.RunConfig(storage_path="/tmp/tune-test"),
            trainer_owns_workers=trainer == "xgboost",
        )

    tuner.assert_not_called()


def test_fit_only_plan_rebinds_runtime_digest_and_disables_output_contract() -> None:
    plan = _resolved_plan(fit_only=True)
    assert plan.distribution_spec is not None
    assert plan.distribution_spec.result_policy is ResultPolicy.FIT_ONLY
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
                "ray": {"storage_path": "s3://bucket/train"},
            },
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=2,
        resume_from="/resume",
        tuning=TrainingTuningConfig(
            enabled=True,
            search_space={"learning_rate": {"type": "choice", "values": [0.2]}},
        ),
    )
    trial = _trial_request(
        base,
        {"learning_rate": 0.2},
        checkpoint_dir="/trial/checkpoint",
        trial_id="trial-1",
    )
    assert trial.algorithm_request.algorithm_config["ray"]["storage_path"] == (
        "s3://bucket/train/tune-trial-1"
    )
    assert trial.resume_from is None
    assert trial.tuning is None
    assert base.tuning is not None and base.tuning.enabled
    assert trial.algorithm_request.algorithm_config["learning_rate"] == 0.2
    assert trial.algorithm_request.algorithm_config["runtime"] == {
        "checkpoint_dir": "/trial/checkpoint"
    }


def test_trial_sampling_preserves_other_declared_defaults(
    monkeypatch, tmp_path
) -> None:
    import tributo.algorithms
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
        def plan(self, trial_request, *_args, fit_only: bool):
            assert fit_only
            seen.append(trial_request.algorithm_request.algorithm_config)
            return SimpleNamespace(distribution_spec=None)

        def execute_plan(self, *_args):
            return SimpleNamespace(execution=SimpleNamespace(metrics={"loss": 0.5}))

    monkeypatch.setattr(tributo.algorithms, "build_algorithm_dispatcher", Dispatcher)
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
    torch_training = {"_tributo_torch_training": {"phase": "training"}}
    torch_callback = _IntermediateReportCallback("train_loss", "epoch")
    torch_callback.after_report(
        None, [{"train_loss": 0.2, "epoch": 1, **torch_training}], None
    )
    assert forwarded[-1] == {"train_loss": 0.2, "epoch": 1}
    stateful_callback = _IntermediateReportCallback("r2", "epoch")
    stateful_callback.after_report(None, [{"epoch": 1, **torch_training}], None)
    assert forwarded[-1] == {"train_loss": 0.2, "epoch": 1}
    stateful_callback.after_report(
        None, [{"r2": -0.5, "rmse": 1.2, "epoch": 2, **torch_training}], None
    )
    assert forwarded.pop() == {"r2": -0.5, "epoch": 2}
    validation_callback = _IntermediateReportCallback("val_loss", "epoch")
    validation_callback.after_report(
        None, [{"train_loss": 0.1, "epoch": 2, **torch_training}], None
    )
    assert forwarded[-1] == {"train_loss": 0.2, "epoch": 1}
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
            SimpleNamespace(strategy=DistributionStrategy.RAY_TRAIN_TORCH),
            _REPORTER,
            id="torch",
        ),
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
        def plan(self, *_args, fit_only: bool):
            assert fit_only
            return plan

        def execute_plan(self, *_args):
            assert _trial_reporter.get() is expected_reporter
            return SimpleNamespace(execution=SimpleNamespace(metrics={"loss": 0.3}))

    monkeypatch.setattr(tributo.algorithms, "build_algorithm_dispatcher", Dispatcher)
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


@pytest.mark.parametrize("progress_attr", ["round", "gradient_norm"])
def test_trainable_reports_iterative_rounds_and_final_progress(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    progress_attr: str,
) -> None:
    import tributo.algorithms
    import tributo.training.portable_tune as portable_tune

    plan = SimpleNamespace(
        distribution_spec=SimpleNamespace(
            strategy=DistributionStrategy.RAY_ITERATIVE_OPTIMIZATION
        )
    )

    class Dispatcher:
        def plan(self, *_args, fit_only: bool):
            assert fit_only
            return plan

        def execute_plan(self, *_args):
            reporter = portable_tune._trial_round_reporter.get()
            assert reporter is not None
            reporter.after_round({"loss": 0.4}, 0)
            reporter.after_round({"loss": 0.3}, 1, intermediate=False)
            return SimpleNamespace(
                execution=SimpleNamespace(metrics={"loss": 0.3, "gradient_norm": 0.1})
            )

    monkeypatch.setattr(tributo.algorithms, "build_algorithm_dispatcher", Dispatcher)
    monkeypatch.setattr(
        tune,
        "get_context",
        lambda: SimpleNamespace(get_trial_dir=lambda: str(tmp_path)),
    )
    reports = []
    monkeypatch.setattr(
        tune, "report", lambda values, **_kwargs: reports.append(values)
    )

    runner = _runner_for_trainable()
    runner._progress_attr = progress_attr
    runner._trainable()({})

    assert reports == [
        {"loss": 0.4, progress_attr: 1},
        {"loss": 0.3, progress_attr: 2},
    ]
    assert portable_tune._trial_round_reporter.get() is None


def test_round_reporter_ignores_duplicate_progress() -> None:
    reports = []
    reporter = _RoundReportCallback("loss", "round", reports.append)

    reporter.after_round({"loss": 0.4}, 0)
    reporter.after_round({"loss": 0.3}, 0)
    reporter.after_round({"gradient_norm": 0.2}, 1)
    reporter.after_round({"loss": 0.2}, 2)
    reporter.after_round({"loss": 0.1}, 3, intermediate=False)

    assert reports == [{"loss": 0.4, "round": 1}, {"loss": 0.2, "round": 3}]
    assert reporter.last_progress == 4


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


@pytest.mark.parametrize(
    ("key", "value", "configured", "error"),
    [
        pytest.param(
            "num_samples", 3, {"num_samples": 2}, ValueError, id="conflicting-count"
        ),
        pytest.param("num_samples", -1, {}, ValueError, id="unbounded"),
        pytest.param("num_samples", True, {}, ValueError, id="boolean"),
        pytest.param(
            "max_concurrent_trials", 0, {}, ValueError, id="unlimited-concurrency"
        ),
        pytest.param("time_budget_s", -1, {}, ValueError, id="negative-time"),
        pytest.param(
            "scheduler",
            None,
            {"scheduler": ASHAScheduler()},
            JobConfigurationError,
            id="preserve-asha",
        ),
        pytest.param(
            "search_alg",
            None,
            {"search_alg": Searcher()},
            JobConfigurationError,
            id="preserve-searcher",
        ),
    ],
)
def test_native_tune_rejects_invalid_overrides(key, value, configured, error) -> None:
    descriptor, request = _descriptor_and_request()
    request = replace(request, ray_options={"tune": {"tune_config": {key: value}}})
    with pytest.raises(error, match=key):
        PortableTuneRunner(
            descriptor,
            request,
            tune.TuneConfig(metric="loss", mode="min", **configured),
            {"learning_rate": tune.grid_search([0.1, 0.2])},
            InputExecutionContext({}),
            InputResolutionContext({}),
        )


@pytest.mark.parametrize("use_timeout", [True, False], ids=["time-budget", "stopper"])
def test_direct_tune_config_preserves_ray_sampling_with_stop_condition(
    use_timeout: bool, tmp_path: Path
) -> None:
    from ray.tune.stopper import TimeoutStopper

    descriptor, request = _descriptor_and_request()
    budget = 3600 if use_timeout else None
    stop = None if use_timeout else TimeoutStopper(3600)
    runner = PortableTuneRunner(
        descriptor,
        request,
        tune.TuneConfig(
            metric="loss", mode="min", num_samples=-1, time_budget_s=budget
        ),
        {"learning_rate": tune.grid_search([0.1])},
        InputExecutionContext({}),
        InputResolutionContext({}),
    )
    with (
        patch("ray.is_initialized", return_value=True),
        patch("ray.tune.with_resources"),
        patch("tributo.training.portable_tune.Tuner") as tuner,
    ):
        runner.run(run_config=tune.RunConfig(storage_path=str(tmp_path), stop=stop))
    args = tuner.call_args.kwargs
    assert args["tune_config"].num_samples == -1
    assert args["tune_config"].time_budget_s == budget
    assert args["run_config"].stop == stop


def test_native_scheduler_and_search_constructor_options() -> None:
    from tributo.training.tune_config import build_tune_components

    _, request = _descriptor_and_request()
    config = TuneSearchConfig(
        metric="loss", scheduler="asha", progress_attr="round", search_alg="bayesopt"
    )
    request = replace(
        request,
        ray_options={
            "tune": {
                "scheduler": {"reduction_factor": 3, "brackets": 2},
                "search_alg": {
                    "random_state": 7,
                    "skip_duplicate": False,
                    "future_option": {"key": [1]},
                },
                "run_config": {"verbose": 0},
            }
        },
    )
    with (
        patch("ray.tune.schedulers.ASHAScheduler") as scheduler,
        patch("ray.tune.search.bayesopt.BayesOptSearch") as searcher,
    ):
        prepared, selected, search = build_tune_components(
            request, config, LINEAR_REGRESSION_DESCRIPTOR, {}, frozenset()
        )
    assert selected is scheduler.return_value and search is searcher.return_value
    scheduler.assert_called_once_with(
        time_attr="round",
        max_t=200,
        stop_last_trials=False,
        reduction_factor=3,
        brackets=2,
    )
    searcher.assert_called_once_with(
        metric="loss",
        mode="min",
        random_state=7,
        skip_duplicate=False,
        future_option={"key": [1]},
    )
    assert prepared.ray_options == {"tune": {"run_config": {"verbose": 0}}}
    assert "scheduler" in request.ray_options["tune"]
    with pytest.raises(ValueError, match="time_attr"):
        build_portable_scheduler(
            config,
            LINEAR_REGRESSION_DESCRIPTOR,
            {},
            frozenset(),
            options={"time_attr": "other"},
        )


@pytest.mark.parametrize("key", ["metrics", "checkpoint"])
def test_native_report_preserves_framework_arguments(key: str) -> None:
    descriptor, request = _descriptor_and_request()
    with pytest.raises(ValueError, match=key):
        PortableTuneRunner(
            descriptor,
            replace(request, ray_options={"tune": {"report": {key: None}}}),
            tune.TuneConfig(metric="loss", mode="min"),
            {"learning_rate": tune.grid_search([0.1])},
            InputExecutionContext({}),
            InputResolutionContext({}),
        )


def test_native_random_search_retains_trial_concurrency(tmp_path: Path) -> None:
    descriptor, request = _descriptor_and_request()
    request = replace(
        request, ray_options={"tune": {"search_alg": {"random_state": 7}}}
    )
    runner = PortableTuneRunner(
        descriptor,
        request,
        tune.TuneConfig(metric="loss", mode="min", max_concurrent_trials=2),
        {"learning_rate": tune.grid_search([0.1, 0.2])},
        InputExecutionContext({}),
        InputResolutionContext({}),
    )
    with (
        patch("ray.is_initialized", return_value=True),
        patch("ray.tune.search.BasicVariantGenerator") as generator,
        patch("ray.tune.with_resources"),
        patch("tributo.training.portable_tune.Tuner") as tuner,
    ):
        runner.run(run_config=tune.RunConfig(storage_path=str(tmp_path)))
    generator.assert_called_once_with(max_concurrent=2, random_state=7)
    selected = tuner.call_args.kwargs["tune_config"]
    assert selected.search_alg is generator.return_value
    assert selected.max_concurrent_trials is None


def test_native_failure_config_respects_fail_fast() -> None:
    from tributo.training.portable_tune import _merge_run_config

    options = {"tune": {"run_config": {"failure_config": {"fail_fast": False}}}}
    original = tune.RunConfig(failure_config=tune.FailureConfig(fail_fast=True))
    with pytest.raises(JobConfigurationError, match="fail_fast"):
        _merge_run_config(original, options)
    options["tune"]["run_config"]["failure_config"]["fail_fast"] = True
    assert _merge_run_config(original, options).failure_config.fail_fast is True
    assert _merge_run_config(tune.RunConfig(), options).failure_config.fail_fast is True


def test_native_run_config_preserves_tune_types_and_callbacks(tmp_path: Path) -> None:
    descriptor, request = _descriptor_and_request()
    options = {
        "failure_config": {"max_failures": 2},
        "checkpoint_config": {"num_to_keep": 3},
    }
    runner = PortableTuneRunner(
        descriptor,
        replace(request, ray_options={"tune": {"run_config": options}}),
        tune.TuneConfig(metric="loss", mode="min"),
        {"learning_rate": tune.grid_search([0.1])},
        InputExecutionContext({}),
        InputResolutionContext({}),
    )
    progress = tune.Callback()
    original = tune.RunConfig(
        storage_path=str(tmp_path),
        checkpoint_config=tune.CheckpointConfig(checkpoint_score_attribute="loss"),
        callbacks=[progress],
    )
    with (
        patch("ray.is_initialized", return_value=True),
        patch("ray.tune.with_resources"),
        patch("tributo.training.portable_tune.Tuner") as tuner,
    ):
        runner.run(run_config=original)
    actual = tuner.call_args.kwargs["run_config"]
    assert isinstance(actual.failure_config, tune.FailureConfig)
    assert actual.failure_config.max_failures == 2
    assert isinstance(actual.checkpoint_config, tune.CheckpointConfig)
    assert actual.checkpoint_config.num_to_keep == 3
    assert actual.checkpoint_config.checkpoint_score_attribute == "loss"
    assert actual.callbacks == [progress]
    assert original.failure_config.max_failures == 0
    assert original.checkpoint_config.num_to_keep is None


@pytest.mark.parametrize(
    ("key", "value"),
    [("callbacks", []), ("failure_config", None), ("checkpoint_config", 1)],
)
def test_native_run_config_rejects_invalid_overrides(key: str, value: object) -> None:
    from tributo.training.portable_tune import _merge_run_config

    original = tune.RunConfig(callbacks=[tune.Callback()])
    with pytest.raises(JobConfigurationError, match=key):
        _merge_run_config(original, {"tune": {"run_config": {key: value}}})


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
        def plan(self, *_args, fit_only: bool):
            assert fit_only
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
    with pytest.raises(JobConfigurationError, match="progress_attr 'done' is reserved"):
        make_runner(tune.TuneConfig(metric="loss"), progress_attr="done")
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


@pytest.mark.parametrize(
    ("path", "model_config", "error"),
    [
        pytest.param("model.max_depth", {}, None, id="omitted-model"),
        pytest.param("training.num_rounds", {}, None, id="omitted-training"),
        pytest.param("typo.max_depth", {}, "not found", id="unknown-parent"),
        pytest.param(
            "model.max_depth", {"model": 1}, "non-mapping", id="scalar-parent"
        ),
        pytest.param("model", {}, "target is a mapping", id="omitted-mapping-target"),
        pytest.param(
            "model.nested",
            {"model": {"nested": {}}},
            "target is a mapping",
            id="mapping-target",
        ),
    ],
)
def test_xgboost_tune_search_paths_match_in_cli_and_sdk(
    tmp_path: Path, path: str, model_config: dict[str, object], error: str | None
) -> None:
    from tributo.algorithms import build_algorithm_dispatcher
    from tributo.algorithms.builtin.xgboost.descriptor import XGBOOST_DESCRIPTOR
    from tributo.cli import _algorithm_execution_inputs, main
    from tributo.config import AlgorithmExecutionConfig

    config = tmp_path / "execution.json"
    config.write_text(
        json.dumps(
            {
                "algorithm": "xgboost",
                "profile": "cluster",
                "worker_count": 2,
                "input": {
                    "ingestion": {
                        "source": {"type": "parquet", "path": str(tmp_path / "train")},
                        "engine": "ray",
                    },
                    "features": ["feature"],
                    "label": "label",
                },
                "algorithm_config": {
                    "data": {"label_col": "label"},
                    "output": {"bundle_uri": str(tmp_path / "bundle")},
                    "ray": {"storage_path": str(tmp_path / "ray")},
                    **model_config,
                },
            }
        ),
        encoding="utf-8",
    )
    space = tmp_path / "space.json"
    space.write_text(
        json.dumps({"search_space": {path: {"type": "choice", "values": [3]}}}),
        encoding="utf-8",
    )

    def plan_trial(runner: PortableTuneRunner, **kwargs: object) -> list:
        trial = _trial_request(
            runner._request, {path: 3}, checkpoint_dir=str(tmp_path / "checkpoint")
        )
        plan = build_algorithm_dispatcher().plan(trial, runner._resolution_context)
        section, key = path.split(".")
        assert plan.algorithm_config[section][key] == 3
        return []

    with (
        patch.object(
            PortableTuneRunner, "run", autospec=True, side_effect=plan_trial
        ) as run,
        patch(
            "tributo.training.portable_tune.select_completed_trial",
            return_value={"parameters": {}},
        ),
        patch("tributo.algorithms.core.RayRuntimeManager") as manager,
    ):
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
                str(tmp_path),
            ],
        )

    parsed = AlgorithmExecutionConfig.model_validate_json(
        config.read_text(encoding="utf-8")
    )
    request, input_context, resolution_context = _algorithm_execution_inputs(parsed)
    runner_args = (
        XGBOOST_DESCRIPTOR,
        request,
        tune.TuneConfig(),
        {path: tune.choice([3])},
        input_context,
        resolution_context,
    )
    if error is not None:
        assert result.exit_code == 1
        assert error in result.output
        run.assert_not_called()
        manager.assert_not_called()
        with pytest.raises(JobConfigurationError, match=error):
            PortableTuneRunner(*runner_args)
        return

    assert result.exit_code == 0, result.output
    run.assert_called_once()
    plan_trial(PortableTuneRunner(*runner_args))


@pytest.mark.parametrize(
    ("descriptor", "path"),
    [
        pytest.param(LIGHTGBM_DESCRIPTOR, "training.num_rounds", id="lightgbm"),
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
        tune.TuneConfig(),
        {path: tune.grid_search([2, 3])},
        InputExecutionContext({}),
        InputResolutionContext({}),
    )


@pytest.mark.parametrize(
    "descriptor, explicit",
    [
        pytest.param(DNN_DESCRIPTOR, False, id="dnn"),
        pytest.param(DNN_REGRESSION_DESCRIPTOR, False, id="dnn-regression"),
        pytest.param(DNN_REGRESSION_DESCRIPTOR, True, id="dnn-regression-explicit"),
        pytest.param(PU_DESCRIPTOR, False, id="pu"),
    ],
)
def test_single_worker_fit_only_tune_is_accepted(
    descriptor: DistributedAlgorithmDescriptor,
    explicit: bool,
    tmp_path: Path,
) -> None:
    resolver = IngestionInputResolver()
    values = {
        "training": IngestionInputInvocation(
            request=IngestionRequest.model_validate(
                {
                    "source": {
                        "type": "parquet",
                        "path": str(tmp_path / "train.parquet"),
                    },
                    "engine": "ray",
                }
            )
        )
    }
    config: dict[str, object] = {"output": {"bundle_uri": str(tmp_path / "bundle")}}
    if descriptor.name == "pu":
        config["loss"] = {"type": "nnpu", "class_prior": 0.25}
    expected_id = descriptor.registration.implementation.implementation_id
    requested_id = expected_id if explicit else None
    request = ExecutionRequest(
        algorithm_request=AlgorithmRequest(
            algorithm=descriptor.name,
            implementation_id=requested_id,
            operation=AlgorithmOperation.FIT,
            input_binding=InputBinding(
                name="train",
                resolver_id=resolver.resolver_id,
                reference="training",
                feature_names=("x0", "x1"),
                label_name="label",
            ),
            algorithm_config=config,
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=1,
    )
    resolution_context = InputResolutionContext(values=values)
    runner = PortableTuneRunner(
        descriptor,
        request,
        tune.TuneConfig(metric="train_loss", mode="min"),
        {},
        InputExecutionContext(values),
        resolution_context,
    )
    registry = AlgorithmRegistrationRegistry()
    registry.register_many(
        (
            DNN_DESCRIPTOR.registration,
            DNN_REGRESSION_DESCRIPTOR.registration,
            PU_DESCRIPTOR.registration,
        )
    )
    planner = AlgorithmPlanner(registry, {resolver.resolver_id: resolver})

    trial = _trial_request(
        runner._request, {}, checkpoint_dir=str(tmp_path / "checkpoint")
    )
    plan = planner.plan(trial, resolution_context, fit_only=True)
    assert plan.implementation.implementation_id == expected_id
    assert request.algorithm_request.implementation_id == requested_id
    assert plan.runtime.worker_count == 1
    assert plan.distribution_spec is not None
    assert plan.distribution_spec.result_policy is ResultPolicy.FIT_ONLY
    assert plan.runtime.distribution_digest == plan.distribution_spec.digest
    assert plan.contract_bindings is None
    plan.validate_integrity()

    with pytest.raises(AlgorithmConfigurationError, match="1 worker"):
        planner.plan(trial, resolution_context)


def test_tune_rejects_request_for_a_different_dnn_implementation() -> None:
    request = ExecutionRequest(
        algorithm_request=replace(
            request_for("dnn", AlgorithmOperation.FIT),
            implementation_id=DNN_DESCRIPTOR.registration.implementation.implementation_id,
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=1,
    )
    with pytest.raises(JobConfigurationError, match="implementation_id"):
        PortableTuneRunner(
            DNN_REGRESSION_DESCRIPTOR,
            request,
            tune.TuneConfig(metric="train_loss", mode="min"),
            {},
            InputExecutionContext({}),
            InputResolutionContext({}),
        )


def test_single_worker_fit_only_requires_an_explicit_declaration() -> None:
    registration = map_reduce_registration()
    registration = replace(
        registration,
        spec=replace(registration.spec, capabilities=(Capability.TUNABLE,)),
        distribution_spec=replace(
            registration.distribution_spec,
            supported_worker_range=WorkerRange(2, 8),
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
    with pytest.raises(JobConfigurationError, match="worker count"):
        PortableTuneRunner(
            descriptor,
            request,
            tune.TuneConfig(metric="loss", mode="min"),
            {},
            InputExecutionContext({}),
            InputResolutionContext({}),
        )
    registry = AlgorithmRegistrationRegistry()
    registry.register(registration)
    resolver = FakeInputResolver()
    planner = AlgorithmPlanner(registry, {resolver.resolver_id: resolver})
    with pytest.raises(AlgorithmConfigurationError, match="1 worker"):
        planner.plan(request, fit_only=True)


@pytest.mark.parametrize(
    ("model", "search_paths", "expected"),
    [
        ({"objective": "binary:logistic"}, (), ("train-logloss", "min")),
        ({"objective": "multi:softprob"}, (), ("train-mlogloss", "min")),
        (
            {"objective": "binary:logistic", "eval_metric": ["auc"]},
            (),
            ("train-auc", "max"),
        ),
        (
            {"objective": "binary:logistic", "disable_default_eval_metric": True},
            (),
            None,
        ),
        ({"objective": "binary:logistic", "eval_metric": ["error"]}, (), None),
        ({"objective": "binary:logistic"}, ("model.eval_metric",), None),
    ],
)
def test_xgboost_tune_default_matches_configured_metrics(model, search_paths, expected):
    from tributo.algorithms.builtin.xgboost.descriptor import XGBOOST_DESCRIPTOR
    from tributo.training.portable_tune import resolve_tune_objective

    request = ExecutionRequest(
        algorithm_request=request_for(
            "xgboost", AlgorithmOperation.FIT, config={"model": model}
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=1,
    )
    if expected is None:
        message = (
            "cannot vary metric settings"
            if search_paths
            else "Set an explicit Tune metric"
        )
        with pytest.raises(JobConfigurationError, match=message):
            resolve_tune_objective(
                XGBOOST_DESCRIPTOR, request, None, None, search_paths=search_paths
            )
    else:
        assert (
            resolve_tune_objective(
                XGBOOST_DESCRIPTOR, request, None, None, search_paths=search_paths
            )
            == expected
        )


@pytest.mark.parametrize(
    ("eval_metric", "search_space", "error"),
    [
        (["auc"], {"model.max_depth": tune.choice([2, 3])}, "will not be reported"),
        (
            ["logloss"],
            {"model.eval_metric": tune.choice(["auc"])},
            "cannot vary metric settings",
        ),
    ],
    ids=["unavailable-explicit-metric", "search-replaces-explicit-metric"],
)
def test_xgboost_tune_rejects_invalid_explicit_metrics_before_training(
    eval_metric, search_space, error
) -> None:
    from tributo.algorithms.builtin.xgboost.descriptor import XGBOOST_DESCRIPTOR

    request = ExecutionRequest(
        algorithm_request=request_for(
            "xgboost",
            AlgorithmOperation.FIT,
            config={
                "model": {"objective": "binary:logistic", "eval_metric": eval_metric}
            },
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=1,
    )
    with pytest.raises(JobConfigurationError, match=error):
        PortableTuneRunner(
            XGBOOST_DESCRIPTOR,
            request,
            tune.TuneConfig(metric="train-logloss"),
            search_space,
            InputExecutionContext({}),
            InputResolutionContext({}),
        )


def test_declared_tune_objectives_validate_before_trial() -> None:
    from tributo.algorithms.builtin.xgboost.descriptor import XGBOOST_DESCRIPTOR
    from tributo.training.portable_tune import resolve_tune_objective

    request = ExecutionRequest(
        algorithm_request=request_for("xgboost", AlgorithmOperation.FIT),
        profile=ExecutionProfile.CLUSTER,
        worker_count=1,
    )
    assert resolve_tune_objective(XGBOOST_DESCRIPTOR, request, None, None) == (
        "train-rmse",
        "min",
    )
    with pytest.raises(JobConfigurationError, match="optimization mode"):
        resolve_tune_objective(XGBOOST_DESCRIPTOR, request, None, "lower")
    with pytest.raises(JobConfigurationError, match="Unknown Tune objective"):
        resolve_tune_objective(XGBOOST_DESCRIPTOR, request, "row_count", None)
    with pytest.raises(JobConfigurationError, match="requires a 'validation'"):
        resolve_tune_objective(XGBOOST_DESCRIPTOR, request, "validation-logloss", None)

    configured = replace(
        request,
        algorithm_request=replace(
            request.algorithm_request,
            algorithm_config={"model": {"eval_metric": ["mae"]}},
        ),
    )
    assert resolve_tune_objective(
        XGBOOST_DESCRIPTOR, configured, "train-mae", "min"
    ) == (
        "train-mae",
        "min",
    )
    with pytest.raises(JobConfigurationError, match="Set the optimization mode"):
        resolve_tune_objective(XGBOOST_DESCRIPTOR, configured, "train-mae", None)


@pytest.mark.parametrize(
    ("descriptor", "metric", "mode"),
    [
        pytest.param(DNN_DESCRIPTOR, "val_loss", "min", id="dnn-loss"),
        pytest.param(
            DNN_REGRESSION_DESCRIPTOR, "val_loss", "min", id="regression-loss"
        ),
        pytest.param(PU_DESCRIPTOR, "val_loss", "min", id="pu-loss"),
        pytest.param(DNN_DESCRIPTOR, "val_accuracy", "max", id="dnn-quality"),
        pytest.param(
            PU_DESCRIPTOR, "val_observed_positive_recall", "max", id="pu-quality"
        ),
    ],
)
def test_torch_tune_accepts_validation_metric_with_val_binding(
    descriptor: DistributedAlgorithmDescriptor, metric: str, mode: str
) -> None:
    from tributo.training.portable_tune import resolve_tune_objective

    request = ExecutionRequest(
        algorithm_request=request_for(descriptor.name, AlgorithmOperation.FIT),
        profile=ExecutionProfile.CLUSTER,
        worker_count=1,
    )
    with pytest.raises(JobConfigurationError, match="requires a 'val'"):
        resolve_tune_objective(descriptor, request, metric, None)

    train = request.algorithm_request.input_bindings.primary
    with_validation = replace(
        request,
        algorithm_request=replace(
            request.algorithm_request,
            input_binding=InputBindingSet((train, replace(train, name="val"))),
        ),
    )
    assert resolve_tune_objective(descriptor, with_validation, metric, None) == (
        metric,
        mode,
    )
    PortableTuneRunner(
        descriptor,
        with_validation,
        tune.TuneConfig(metric=metric, mode=mode),
        {},
        InputExecutionContext({}),
        InputResolutionContext({}),
        progress_attr="epoch",
    )


def test_dnn_regression_tune_uses_loss_and_rejects_classification_metrics() -> None:
    from tributo.training.portable_tune import resolve_tune_objective

    descriptor = DNN_REGRESSION_DESCRIPTOR
    request = ExecutionRequest(
        algorithm_request=replace(
            request_for("dnn", AlgorithmOperation.FIT),
            implementation_id=descriptor.registration.implementation.implementation_id,
        ),
        profile=ExecutionProfile.LOCAL,
        worker_count=1,
    )
    assert resolve_tune_objective(descriptor, request, None, None) == (
        "train_loss",
        "min",
    )
    for name in ("accuracy", "val_accuracy"):
        with pytest.raises(JobConfigurationError, match="not reported"):
            resolve_tune_objective(descriptor, request, name, None)


def test_torch_tune_accepts_training_objective_with_required_role() -> None:
    registration = DNN_DESCRIPTOR.registration
    descriptor = replace(
        DNN_DESCRIPTOR,
        registration=replace(
            registration,
            spec=replace(
                registration.spec,
                tune_objectives=(TuneObjective("train_loss", "min", "train"),),
            ),
        ),
    )
    request = ExecutionRequest(
        algorithm_request=request_for(descriptor.name, AlgorithmOperation.FIT),
        profile=ExecutionProfile.CLUSTER,
        worker_count=1,
    )
    PortableTuneRunner(
        descriptor,
        request,
        tune.TuneConfig(metric="train_loss", mode="min"),
        {},
        InputExecutionContext({}),
        InputResolutionContext({}),
        progress_attr="epoch",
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
