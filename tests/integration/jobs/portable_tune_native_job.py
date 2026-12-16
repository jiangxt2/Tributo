"""Exercise native Tune configuration with the Core distributed test fixture."""

from __future__ import annotations

import json
import uuid
from copy import copy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import ray
from ray import tune

from tests.algorithms.conftest import dispatcher_for, request_for
from tests.algorithms.test_decomposition_runtimes import _registration
from tributo.algorithms.api import (
    AlgorithmOperation,
    DistributedAlgorithmDescriptor,
    DistributionStrategy,
    ExecutionProfile,
    ExecutionRequest,
    WorkerResources,
)
from tributo.algorithms.input import FakeInputInvocation, FakeTabularPayload
from tributo.algorithms.spi import InputExecutionContext, InputResolutionContext
from tributo.integrations.algorithm_runtimes.iterative_optimization import (
    RayIterativeOptimizationRuntime,
)
from tributo.training.algorithm_spec import Capability
from tributo.training.portable_tune import PortableTuneRunner


def trainable(sampled_values: dict, inner_runner: PortableTuneRunner) -> None:
    import tributo.algorithms

    dispatcher = dispatcher_for(
        inner_runner._descriptor.registration, RayIterativeOptimizationRuntime()
    )
    plan = dispatcher.plan
    execute_plan = dispatcher.execute_plan

    def checked_plan(request, context, *, fit_only: bool):
        assert fit_only
        assert (
            request.algorithm_request.algorithm_config["search"]["value"]
            == (sampled_values["search.value"])
        )
        return plan(request, context, fit_only=fit_only)

    def checked_execute(plan, context):
        result = execute_plan(plan, context)
        assert result.execution_receipt is not None
        assert len(result.execution_receipt.workers) == 2
        return result

    dispatcher.plan = checked_plan
    dispatcher.execute_plan = checked_execute
    with patch.object(
        tributo.algorithms, "build_algorithm_dispatcher", lambda: dispatcher
    ):
        inner_runner._trainable()(sampled_values)


def main() -> None:
    ray.init(address="auto")
    root = Path("/workspace/tributo-work") / f"native-tune-{uuid.uuid4().hex}"
    registration = _registration(DistributionStrategy.RAY_ITERATIVE_OPTIMIZATION)
    assert registration.distribution_spec is not None
    registration = replace(
        registration,
        spec=replace(
            registration.spec,
            capabilities=(*registration.spec.capabilities, Capability.TUNABLE),
        ),
        implementation=replace(
            registration.implementation,
            allowed_config_keys=("feature_count", "runtime", "search"),
        ),
        distribution_spec=replace(
            registration.distribution_spec,
            supported_execution_profiles=(ExecutionProfile.CLUSTER,),
            resources_per_worker=WorkerResources(num_cpus=1),
        ),
    )
    descriptor = DistributedAlgorithmDescriptor(
        package_name="tests-portable-tune",
        package_version="1.0.0",
        tributo_version_spec=">=1,<2",
        registration=registration,
    )
    context = {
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
    request = ExecutionRequest(
        algorithm_request=request_for(
            registration.spec.name, AlgorithmOperation.FIT, config={"feature_count": 2}
        ),
        profile=ExecutionProfile.CLUSTER,
        worker_count=2,
    )
    runner = PortableTuneRunner(
        descriptor,
        request,
        tune.TuneConfig(metric="loss", mode="min", max_concurrent_trials=1),
        {"search.value": tune.grid_search([1, 2])},
        InputExecutionContext(context),
        InputResolutionContext(values=context),
    )
    inner_runner = copy(runner)
    runner._trainable = lambda: tune.with_parameters(
        trainable, inner_runner=inner_runner
    )
    results = runner.run(
        run_config=tune.RunConfig(name="experiment", storage_path=str(root))
    )
    assert results.num_errors == 0 and len(results) == 2
    assert {result.config["search.value"] for result in results} == {1, 2}
    assert all(np.isfinite(result.metrics["loss"]) for result in results)
    assert len({result.path for result in results}) == 2
    assert all(result.checkpoint is None for result in results)
    assert not (root / "bundle").exists()
    print("RESULT: " + json.dumps({"trials": len(results), "bundles": 0}))


if __name__ == "__main__":
    main()
