"""Conformance tests for portable algorithm registration and planning."""

from __future__ import annotations

import sys
from dataclasses import replace

import pytest

from tests.algorithms.conftest import request_for
from tests.algorithms.test_portable_models import _formal_descriptor
from tributo.algorithms.api import (
    AlgorithmOperation,
    DistributionStrategy,
    ExecutionProfile,
    ExecutionRequest,
)
from tributo.algorithms.api.models import FORMAL_DISTRIBUTED_STRATEGY_CONTRACTS
from tributo.algorithms.core import AlgorithmPlanner, AlgorithmRegistrationRegistry
from tributo.algorithms.input import FakeInputResolver


@pytest.mark.parametrize(
    "strategy",
    [
        DistributionStrategy.RAY_MAP_REDUCE,
        DistributionStrategy.RAY_JOBLIB_ESTIMATOR,
        DistributionStrategy.RAY_PARALLEL_ENSEMBLE,
        DistributionStrategy.RAY_ITERATIVE_OPTIMIZATION,
        DistributionStrategy.RAY_TRAIN_COLLECTIVE,
        DistributionStrategy.FRAMEWORK_NATIVE,
    ],
)
def test_portable_strategies_share_one_planning_contract(strategy) -> None:
    module = "tests.support.portable_algorithms"
    sys.modules.pop(module, None)
    descriptor = _formal_descriptor(strategy)
    registration = descriptor.registration
    contract = FORMAL_DISTRIBUTED_STRATEGY_CONTRACTS[strategy]

    class Resolver(FakeInputResolver):
        def describe(self, binding, context):
            return replace(
                super().describe(binding, context),
                engine_id="tributo.ray_data",
                view_kind="ray_data",
                compatible_worker_input_adapter_refs=(
                    contract.worker_input_adapter_ref,
                ),
            )

    registry = AlgorithmRegistrationRegistry()
    registry.register(registration)
    resolver = Resolver()
    request = ExecutionRequest(
        algorithm_request=request_for(descriptor.name, AlgorithmOperation.FIT),
        profile=ExecutionProfile.LOCAL,
        worker_count=1,
    )
    plan = AlgorithmPlanner(registry, {resolver.resolver_id: resolver}).plan(request)

    assert plan.resolution.execution_mode is contract.execution_mode
    assert plan.runtime.topology is contract.topology
    assert plan.runtime.runtime_id == contract.runtime_id
    assert plan.distribution_spec == registration.distribution_spec
    assert module not in sys.modules
    plan.validate_integrity()
