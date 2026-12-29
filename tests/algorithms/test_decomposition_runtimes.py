"""Execution tests for Core-owned single-model decomposition runtimes."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import ray
from click.testing import CliRunner

from tributo.algorithms.api import (
    AlgorithmExecutionError,
    AlgorithmOperation,
    AlgorithmRegistration,
    BackendInputCompatibility,
    DistributionSpec,
    DistributionStrategy,
    EnvironmentSpec,
    ExecutionMode,
    ExecutionProfile,
    ExecutionRequest,
    ImplementationDescriptor,
    InputDistribution,
    IterativeOptimizationPolicy,
    JoblibEstimatorPolicy,
    ParallelEnsemblePolicy,
    QualifiedReference,
    ResolvedAlgorithmPlan,
    ResultPolicy,
    RuntimeTopology,
    StateCoordination,
    WorkerRange,
    WorkerResources,
)
from tributo.algorithms.core import (
    AlgorithmPlanner,
    AlgorithmRegistrationRegistry,
    AlgorithmRunCoordinator,
)
from tributo.algorithms.input import (
    FakeInputInvocation,
    FakeInputResolver,
    FakeInputRuntimeAdapter,
    FakeTabularPayload,
)
from tributo.algorithms.spi import (
    InputExecutionContext,
    ResolvedInputLease,
    RuntimeInputBinding,
    WorkerInputPayload,
)
from tributo.integrations.algorithm_runtimes.iterative_optimization import (
    RayIterativeOptimizationRuntime,
)
from tributo.integrations.algorithm_runtimes.joblib_estimator import (
    RayJoblibEstimatorRuntime,
)
from tributo.integrations.algorithm_runtimes.parallel_ensemble import (
    RayParallelUnitRuntime,
)
from tributo.training.portable_tune import (
    _RoundReportCallback,
    _trial_round_reporter,
)

from .conftest import make_spec, request_for

pytestmark = [
    pytest.mark.distributed,
    pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning"),
]


@pytest.fixture(scope="module", autouse=True)
def local_ray(request: pytest.FixtureRequest) -> Iterator[None]:
    """Run the decomposition DAGs on real local Ray processes."""
    ray.init(
        num_cpus=getattr(request, "param", 4),
        include_dashboard=True,
        log_to_driver=False,
    )
    try:
        yield
    finally:
        ray.shutdown()


def _compatibility(topology: RuntimeTopology) -> BackendInputCompatibility:
    return BackendInputCompatibility(
        accepted_input_views=("materialized_tabular",),
        accepted_ingestion_engines=("tributo.fake_tabular",),
        required_input_capabilities=("materializable", "shardable"),
        supported_explicit_adapters=(
            QualifiedReference.parse("tributo.algorithms.input.fake:prepare_input"),
        ),
        distribution_policy=(topology,),
    )


def _registration(
    strategy: DistributionStrategy,
    *,
    max_rounds: int = 4,
) -> AlgorithmRegistration:
    if strategy is DistributionStrategy.RAY_JOBLIB_ESTIMATOR:
        mode = ExecutionMode.JOBLIB_ESTIMATOR
        topology = RuntimeTopology.RAY_JOBLIB_ESTIMATOR
        implementation = "tests.support.decomposition_algorithms:JoblibProbeRecipe"
        runtime_id = "tributo.ray_joblib_estimator"
        input_distribution = InputDistribution.FULL_DATASET
        coordination = StateCoordination.ESTIMATOR_INTERNAL
        policy = JoblibEstimatorPolicy(max_materialized_rows=64)
        allowed_keys = ("task_count",)
    elif strategy is DistributionStrategy.RAY_PARALLEL_ENSEMBLE:
        mode = ExecutionMode.PARALLEL_ENSEMBLE
        topology = RuntimeTopology.RAY_PARALLEL_ENSEMBLE
        implementation = (
            "tests.support.decomposition_algorithms:ParallelThresholdEnsemble"
        )
        runtime_id = "tributo.ray_parallel_ensemble"
        input_distribution = InputDistribution.FULL_DATASET
        coordination = StateCoordination.ORDERED_ENSEMBLE
        policy = ParallelEnsemblePolicy(max_units=8)
        allowed_keys = ("runtime", "seed", "unit_count")
    else:
        mode = ExecutionMode.ITERATIVE_OPTIMIZATION
        topology = RuntimeTopology.RAY_ITERATIVE_OPTIMIZATION
        implementation = (
            "tests.support.decomposition_algorithms:BinaryLogisticOptimization"
        )
        runtime_id = "tributo.ray_iterative_optimization"
        input_distribution = InputDistribution.SHARDED
        coordination = StateCoordination.ITERATIVE_GLOBAL
        policy = IterativeOptimizationPolicy(max_rounds=max_rounds)
        allowed_keys = ("feature_count", "runtime")
    name = strategy.value
    return AlgorithmRegistration(
        spec=make_spec(name, operations=("fit",), mode=mode),
        implementation=ImplementationDescriptor(
            implementation_id=f"tests.{name}",
            version="1.0.0",
            execution_mode=mode,
            implementation_ref=QualifiedReference.parse(implementation),
            executable_factory_ref=QualifiedReference.parse(
                "tributo.integrations.algorithm_runtimes.decomposition:create_algorithm"
            ),
            operations=(AlgorithmOperation.FIT,),
            input_compatibility=_compatibility(topology),
            allowed_config_keys=allowed_keys,
            runtime_id=runtime_id,
            worker_input_adapter_ref=QualifiedReference.parse(
                "tributo.algorithms.input.fake:prepare_input"
            ),
        ),
        environment=EnvironmentSpec(environment_id=f"tests.{name}"),
        distribution_spec=DistributionSpec(
            strategy=strategy,
            supported_worker_range=WorkerRange(1, 4),
            supported_execution_profiles=(ExecutionProfile.LOCAL,),
            resources_per_worker=WorkerResources(num_cpus=0),
            input_distribution=input_distribution,
            state_coordination=coordination,
            policy=policy,
            result_policy=ResultPolicy.FIT_ONLY,
        ),
        is_default=True,
    )


def _execute(
    strategy: DistributionStrategy,
    runtime: object,
    *,
    config: dict[str, object],
    max_rounds: int = 4,
    resume_from: str | None = None,
    input_adapter: FakeInputRuntimeAdapter | None = None,
):
    registration = _registration(strategy, max_rounds=max_rounds)
    registry = AlgorithmRegistrationRegistry()
    registry.register(registration)
    resolver = FakeInputResolver()
    planner = AlgorithmPlanner(registry, {resolver.resolver_id: resolver})
    plan = planner.plan(
        ExecutionRequest(
            algorithm_request=request_for(
                strategy.value,
                AlgorithmOperation.FIT,
                config=config,
            ),
            profile=ExecutionProfile.LOCAL,
            worker_count=2,
            resume_from=resume_from,
        )
    )
    coordinator = AlgorithmRunCoordinator(
        resolvers={resolver.resolver_id: resolver},
        input_adapters={
            resolver.resolver_id: input_adapter or FakeInputRuntimeAdapter()
        },
        runtimes={runtime.runtime_id: runtime},
    )
    return coordinator.execute(
        plan,
        InputExecutionContext(
            {
                "binary-fixture": FakeInputInvocation(
                    FakeTabularPayload(
                        {
                            "x0": (-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0),
                            "x1": (-1.0, -0.5, -0.2, -0.1, 0.1, 0.2, 0.5, 1.0),
                            "label": (0, 0, 0, 0, 1, 1, 1, 1),
                        }
                    )
                )
            }
        ),
    )


@pytest.mark.slow
def test_joblib_runtime_observes_estimator_internal_workers() -> None:
    result = _execute(
        DistributionStrategy.RAY_JOBLIB_ESTIMATOR,
        RayJoblibEstimatorRuntime(),
        config={"task_count": 4},
    )

    receipt = result.execution_receipt
    assert receipt is not None
    assert receipt.distributed is True
    assert receipt.execution_capability == "estimator_internal_parallel"
    assert len(receipt.workers) == 2
    assert receipt.state.details["joblib_task_count"] >= 2
    assert receipt.driver_materialized_training_rows == 0


@pytest.mark.slow
@pytest.mark.timeout(90)
@pytest.mark.parametrize("local_ray", [pytest.param(1, id="one-cpu")], indirect=True)
def test_joblib_single_worker_reads_parquet_on_one_cpu(tmp_path: Path) -> None:
    from tributo.cli import main

    source = tmp_path / "train.parquet"
    pq.write_table(
        pa.table({"x": [-3.0, -1.0, 1.0, 3.0], "label": [0, 0, 1, 1]}), source
    )
    config = tmp_path / "execution.json"
    config.write_text(
        json.dumps(
            {
                "algorithm": "random_forest",
                "implementation_id": "tributo.official.random_forest.joblib",
                "profile": "cluster",
                "worker_count": 1,
                "input": {
                    "ingestion": {
                        "engine": "ray",
                        "source": {"type": "parquet", "path": str(source)},
                    },
                    "features": ["x"],
                    "label": "label",
                },
                "algorithm_config": {
                    "n_estimators": 4,
                    "output": {"bundle_uri": str(tmp_path / "bundle")},
                },
            }
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(main, ["algo", "run", "--config", str(config)])
    assert result.exit_code == 0, result.output
    run = json.loads(result.stdout)
    assert run["status"] == "succeeded"
    receipt = run["execution_receipt"]
    assert receipt["execution_capability"] == "single_worker"
    assert receipt["input_complete"] is True
    (worker,) = receipt["workers"]
    assert worker["resources"]["num_cpus"] == 1
    assert worker["input_rows"]["train"] == 4


@pytest.mark.slow
def test_parallel_ensemble_runtime_proves_unit_coverage() -> None:
    result = _execute(
        DistributionStrategy.RAY_PARALLEL_ENSEMBLE,
        RayParallelUnitRuntime(),
        config={"seed": 7, "unit_count": 4},
    )

    receipt = result.execution_receipt
    assert receipt is not None
    assert receipt.distributed is True
    assert receipt.execution_capability == "single_model_distributed"
    assert receipt.state.details["unit_count"] == 4
    assert len({worker.worker_id for worker in receipt.workers}) == 2


@pytest.mark.slow
def test_parallel_ensemble_checkpoint_resumes_and_rejects_corruption(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "ensemble-checkpoint"
    config = {
        "runtime": {"checkpoint_dir": str(checkpoint)},
        "seed": 7,
        "unit_count": 4,
    }
    first = _execute(
        DistributionStrategy.RAY_PARALLEL_ENSEMBLE,
        RayParallelUnitRuntime(),
        config=config,
    )
    resumed = _execute(
        DistributionStrategy.RAY_PARALLEL_ENSEMBLE,
        RayParallelUnitRuntime(),
        config=config,
        resume_from=str(checkpoint),
    )

    assert first.execution_receipt is not None
    assert resumed.execution_receipt is not None
    assert resumed.execution_receipt.state.details["resumed"] is True
    assert resumed.execution_receipt.state.details["restored_unit_count"] == 4
    assert (checkpoint / "manifest.json").is_file()

    (checkpoint / "workers" / "rank-0.bin").write_bytes(b"corrupted")
    with pytest.raises(AlgorithmExecutionError, match="digest mismatch"):
        _execute(
            DistributionStrategy.RAY_PARALLEL_ENSEMBLE,
            RayParallelUnitRuntime(),
            config=config,
            resume_from=str(checkpoint),
        )


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_iteration_limit_in_sdk_cli_and_resume(tmp_path: Path) -> None:
    import numpy as np

    from tests.training.jobs.tune_objectives_gate_job import (
        Case,
        configuration,
        write_input,
    )
    from tributo.algorithms import build_algorithm_dispatcher
    from tributo.algorithms.api import AlgorithmConfigurationError
    from tributo.cli import _algorithm_execution_inputs, main
    from tributo.exporting.runtime import BundleModelLoader

    case = Case("linear_regression", "max_iter", (1, 2))
    source = write_input(tmp_path)
    config = configuration(case, tmp_path, source)
    checkpoint = tmp_path / "checkpoint"
    options = {
        "max_iter": 2,
        "runtime": {"checkpoint_dir": str(checkpoint)},
        "output": {"bundle_uri": str(tmp_path / "sdk")},
    }
    config = config.model_copy(update={"algorithm_config": options})
    request, inputs, resolution = _algorithm_execution_inputs(config)
    dispatcher = build_algorithm_dispatcher()
    result = dispatcher.execute(request, inputs, resolution_context=resolution)
    assert result.execution_receipt is not None
    assert result.execution_receipt.state.details["rounds_completed"] == 2
    bundles = {"sdk": result.execution.outputs["bundle_uri"]}
    losses = {"sdk": result.execution.metrics["loss"]}
    with pytest.raises(AlgorithmConfigurationError, match="already completed 2 rounds"):
        dispatcher.execute(
            replace(request, resume_from=str(checkpoint)),
            inputs,
            resolution_context=resolution,
        )
    path = tmp_path / "execution.json"
    for name, limit in (("cli", 2), ("resumed", 201)):
        payload = config.model_dump(mode="json", exclude_none=True)
        payload["algorithm_config"] = {
            "max_iter": limit,
            "output": {"bundle_uri": str(tmp_path / name)},
        }
        if name == "resumed":
            payload["resume_from"] = str(checkpoint)
        path.write_text(json.dumps(payload))
        run = CliRunner().invoke(main, ["algo", "run", "--config", str(path)])
        assert run.exit_code == 0, run.output
        response = json.loads(run.stdout)
        bundles[name] = response["outputs"]["bundle_uri"]
        losses[name] = response["metrics"]["loss"]
        details = response["execution_receipt"]["state"]["details"]
        assert details["rounds_completed"] == limit
        assert details["resumed"] is (name == "resumed")
    data = pq.read_table(source)
    features = np.column_stack([data["x"], data["z"]]).astype(np.float32)
    predictions = {}
    for name, uri in bundles.items():
        with BundleModelLoader().open(str(uri), use_case="batch") as model:
            predictions[name] = model.predict({"float_input": features})[
                "variable"
            ].ravel()
        mse = np.mean((predictions[name] - data["target"].to_numpy()) ** 2)
        assert losses[name] == pytest.approx(mse, rel=1e-5)
    np.testing.assert_allclose(predictions["sdk"], predictions["cli"])
    assert losses["resumed"] < losses["sdk"]


@pytest.mark.slow
@pytest.mark.timeout(150)
@pytest.mark.parametrize(
    ("name", "limit"),
    [("linear_regression", 2), ("kmeans", 101), ("logistic_regression", 2)],
)
def test_iteration_limit_controls_tune_trial_progress(
    tmp_path: Path, name: str, limit: int
) -> None:
    import numpy as np
    from ray import tune

    from tests.training.jobs.tune_objectives_gate_job import Case, configuration
    from tributo.cli import _algorithm_execution_inputs
    from tributo.training.portable_tune import (
        PortableTuneRunner,
        select_completed_trial,
    )
    from tributo.training.registry import _registry

    # Spread the data beyond the initial centers so K-Means needs over 100 rounds.
    x = np.linspace(-12, 12, 2048) if name == "kmeans" else np.array([-1.0, 1.0])
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"x": x, "target": x, "label": (x > 0).astype(int)}), path)
    case = Case(name, "max_iter", (1, limit))
    config = configuration(case, tmp_path, path)
    assert config.input is not None
    config.input.features = ["x"]
    if name == "kmeans":
        config.algorithm_config.update(n_clusters=20, seed=0)
    else:
        config.algorithm_config.update(feature_count=1, learning_rate=1.0)
    request, inputs, resolution = _algorithm_execution_inputs(config)
    runner = PortableTuneRunner(
        _registry.distributed_descriptor(name, AlgorithmOperation.FIT, None),
        request,
        tune.TuneConfig(max_concurrent_trials=1),
        {"max_iter": tune.grid_search(list(case.candidates))},
        inputs,
        resolution,
        progress_attr="round",
        report_completion=True,
    )
    trials = runner.run(
        run_config=tune.RunConfig(
            name="limits",
            storage_path=str(tmp_path),
            verbose=0,
            failure_config=tune.FailureConfig(fail_fast=True),
        )
    )
    assert {r.config["max_iter"]: r.metrics["round"] for r in trials} == {
        1: 1,
        limit: limit,
    }
    metric = "inertia" if name == "kmeans" else "loss"
    scores = {r.config["max_iter"]: r.metrics[metric] for r in trials}
    if name == "linear_regression":
        # On y = x the two updates give slopes 1 and 0.5, respectively.
        assert scores == pytest.approx({1: 0.0, 2: 0.25})
    elif name == "logistic_regression":
        # Symmetric samples give a zero intercept and a first Newton step of 2/3.
        assert scores[1] == pytest.approx(np.logaddexp(0, -2 / 3))
    else:
        initial = np.random.default_rng(0).normal(size=20)
        labels = np.abs(x[:, None] - initial).argmin(axis=1)
        centers = np.bincount(labels, weights=x) / np.bincount(labels)
        distances = np.min((x[:, None] - centers) ** 2, axis=1)
        assert scores[1] == pytest.approx(distances.mean())
    best = select_completed_trial(trials, metric, "min", frozenset({"max_iter"}))
    assert best["parameters"] == {
        "max_iter": 1 if name == "linear_regression" else limit
    }


@pytest.mark.slow
def test_iterative_runtime_proves_round_coverage_and_checkpoint(tmp_path) -> None:
    checkpoint = tmp_path / "logistic-checkpoint"
    reports = []
    reporter = _RoundReportCallback("loss", "round", reports.append)
    token = _trial_round_reporter.set(reporter)
    try:
        result = _execute(
            DistributionStrategy.RAY_ITERATIVE_OPTIMIZATION,
            RayIterativeOptimizationRuntime(),
            config={
                "feature_count": 2,
                "runtime": {"checkpoint_dir": str(checkpoint)},
            },
        )
    finally:
        _trial_round_reporter.reset(token)

    assert [report["round"] for report in reports] == [1, 2, 3]
    assert reporter.last_progress == 4
    assert all(report["loss"] > 0 for report in reports)
    receipt = result.execution_receipt
    assert receipt is not None
    assert receipt.distributed is True
    assert receipt.state.details["rounds_completed"] == 4
    assert receipt.state.details["expected_input_rows"] == 8
    assert receipt.state.details["observed_input_rows"] == 8
    assert (checkpoint / "manifest.json").is_file()
    assert (checkpoint / "state.bin").is_file()


@pytest.mark.slow
def test_iterative_checkpoint_resumes_and_rejects_corruption(tmp_path: Path) -> None:
    checkpoint = tmp_path / "iterative-resume"
    config = {
        "feature_count": 2,
        "runtime": {"checkpoint_dir": str(checkpoint)},
    }
    _execute(
        DistributionStrategy.RAY_ITERATIVE_OPTIMIZATION,
        RayIterativeOptimizationRuntime(),
        config=config,
        max_rounds=2,
    )
    resumed = _execute(
        DistributionStrategy.RAY_ITERATIVE_OPTIMIZATION,
        RayIterativeOptimizationRuntime(),
        config=config,
        max_rounds=4,
        resume_from=str(checkpoint),
    )

    assert resumed.execution_receipt is not None
    assert resumed.execution_receipt.state.details["resumed"] is True
    assert resumed.execution_receipt.state.details["rounds_completed"] == 4

    (checkpoint / "state.bin").write_bytes(b"corrupted")
    with pytest.raises(AlgorithmExecutionError, match="Ray iterative optimization"):
        _execute(
            DistributionStrategy.RAY_ITERATIVE_OPTIMIZATION,
            RayIterativeOptimizationRuntime(),
            config=config,
            max_rounds=6,
            resume_from=str(checkpoint),
        )


@pytest.mark.slow
def test_iterative_runtime_rejects_short_shard_after_normal_worker_update() -> None:
    class ShortShardAdapter(FakeInputRuntimeAdapter):
        def bind(
            self, lease: ResolvedInputLease, plan: ResolvedAlgorithmPlan
        ) -> RuntimeInputBinding:
            binding = super().bind(lease, plan)
            first, second = binding.payloads
            assert isinstance(first, WorkerInputPayload)
            assert isinstance(first.value, FakeTabularPayload)
            shortened = FakeTabularPayload(
                {
                    name: values[:-1]
                    for name, values in first.value.columns_by_name.items()
                }
            )
            return RuntimeInputBinding((replace(first, value=shortened), second))

    with pytest.raises(AlgorithmExecutionError) as error:
        _execute(
            DistributionStrategy.RAY_ITERATIVE_OPTIMIZATION,
            RayIterativeOptimizationRuntime(),
            config={"feature_count": 2},
            input_adapter=ShortShardAdapter(),
        )

    assert (
        "iterative round input coverage is incomplete: expected=8, observed=7"
        in str(error.value.__cause__)
    )
