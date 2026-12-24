"""Contract tests for the low-code PyTorch recipe builder."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from tests.support.runtime_versions import RAY_VERSION
from tributo.algorithms import AlgorithmBuilder, TorchRecipe
from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    DistributedAlgorithmDescriptor,
    EnvironmentSpec,
    ExecutionMode,
    ExecutionProfile,
    MetricReduction,
    ResultPolicy,
    TorchPolicy,
    WorkerRange,
    WorkerResources,
)

from .conftest import make_spec


def _builder_options() -> dict[str, Any]:
    return {
        "spec": make_spec(
            "external_torch_recipe",
            operations=("fit",),
            mode=ExecutionMode.RAY_TRAIN_TORCH,
            default_config={
                "model": {"input_features": 2},
                "output": {"bundle_uri": "./bundle"},
            },
        ),
        "implementation_id": "example.torch_recipe.binary_linear",
        "implementation_version": "1.0.0",
        "environment": EnvironmentSpec(
            environment_id="example.torch_recipe.v1",
            dependencies=(
                "example-torch-recipe==1.0.0",
                f"ray=={RAY_VERSION}",
                "torch>=2.5.0",
            ),
        ),
        "supported_worker_range": WorkerRange(1, 8),
        "supported_execution_profiles": (
            ExecutionProfile.LOCAL,
            ExecutionProfile.CLUSTER,
        ),
        "resources_per_worker": WorkerResources(num_cpus=1),
        "package_name": "example-torch-recipe",
        "package_version": "1.0.0",
        "tributo_version_spec": ">=1,<2",
        "code_digest": "0" * 64,
        "descriptor_api_version": 1,
    }


def _descriptor(**metric_options: Any) -> DistributedAlgorithmDescriptor:
    return AlgorithmBuilder.from_torch(
        recipe="tests.support.torch_recipe:BinaryLinearRecipe",
        **_builder_options(),
        **metric_options,
    )


def test_torch_recipe_has_only_typed_math_and_export_hooks() -> None:
    abstract_methods = TorchRecipe.__abstractmethods__

    assert abstract_methods == {
        "adapt_batch",
        "artifact_plan",
        "build_modules",
        "configure_optimizers",
        "metric_plan",
        "training_step",
    }
    assert "execution_plan" not in abstract_methods


def test_builder_lowers_recipe_to_unified_torch_runtime() -> None:
    descriptor = _descriptor(metric_reducers={"accuracy": MetricReduction.SUM_COUNT})
    registration = descriptor.registration

    assert registration.implementation.runtime_id == "tributo.ray_train_torch"
    assert str(registration.implementation.implementation_ref) == (
        "tests.support.torch_recipe:BinaryLinearRecipe"
    )
    assert str(registration.implementation.executable_factory_ref) == (
        "tributo.integrations.algorithm_runtimes.ray_train_torch:create_torch_algorithm"
    )
    assert str(registration.implementation.exporter_ref) == (
        "tributo.integrations.algorithm_runtimes.ray_train_torch:"
        "export_ray_train_torch_result"
    )
    assert registration.distribution_spec is not None
    assert registration.distribution_spec.result_policy is ResultPolicy.BUNDLE_REQUIRED
    assert registration.distribution_spec.policy.metric_reducers == {
        "accuracy": MetricReduction.SUM_COUNT,
        "train_loss": MetricReduction.SUM_COUNT,
    }
    assert registration.implementation.allowed_config_keys == (
        "data",
        "loss",
        "metrics",
        "model",
        "optimizer",
        "output",
        "ray",
        "training",
    )


def test_builder_rejects_train_loss_reducer_override() -> None:
    with pytest.raises(AlgorithmConfigurationError, match="train_loss"):
        _descriptor(metric_reducers={"train_loss": MetricReduction.MAX})


def test_builder_can_inherit_metric_reducers_from_policy() -> None:
    policy = _descriptor(
        metric_reducers={"accuracy": MetricReduction.SUM_COUNT}
    ).registration.distribution_spec.policy

    inherited = _descriptor(policy=policy).registration.distribution_spec.policy
    assert inherited == policy
    with pytest.raises(AlgorithmConfigurationError, match="metric reducers conflict"):
        _descriptor(policy=policy, metric_reducers={})


def test_builder_defaults_to_train_loss_without_metric_declarations() -> None:
    policy = _descriptor().registration.distribution_spec.policy
    assert policy.metric_reducers == {"train_loss": MetricReduction.SUM_COUNT}


def test_adapter_builder_inherits_metric_reducers_and_keeps_validation() -> None:
    distribution = _descriptor(
        metric_reducers={"accuracy": MetricReduction.SUM_COUNT}
    ).registration.distribution_spec
    assert distribution is not None
    recipe_policy = distribution.policy
    assert isinstance(recipe_policy, TorchPolicy)
    adapter_policy = replace(recipe_policy, loop_owner="adapter")
    options = _builder_options()
    options["adapter"] = "tests.training.jobs.graph_core_gate_job:GraphCoreAdapter"
    options["policy"] = adapter_policy

    inherited = AlgorithmBuilder.from_torch_adapter(**options)
    explicit = AlgorithmBuilder.from_torch_adapter(
        **options, metric_reducers=adapter_policy.metric_reducers
    )
    assert inherited == explicit

    with pytest.raises(AlgorithmConfigurationError, match="metric reducers conflict"):
        AlgorithmBuilder.from_torch_adapter(**options, metric_reducers={})
    with pytest.raises(AlgorithmConfigurationError, match="train_loss"):
        AlgorithmBuilder.from_torch_adapter(
            **options, metric_reducers={"train_loss": MetricReduction.MAX}
        )
    with pytest.raises(AlgorithmConfigurationError, match="policy.loop_owner"):
        AlgorithmBuilder.from_torch_adapter(**(options | {"policy": recipe_policy}))


@pytest.mark.parametrize("backend", ["auto", "gloo", "nccl"])
def test_adapter_builder_preserves_policy_backend(backend: str) -> None:
    recipe_distribution = _descriptor().registration.distribution_spec
    assert recipe_distribution is not None
    assert isinstance(recipe_distribution.policy, TorchPolicy)
    policy = replace(recipe_distribution.policy, loop_owner="adapter", backend=backend)

    descriptor = AlgorithmBuilder.from_torch_adapter(
        adapter="tests.training.jobs.graph_core_gate_job:GraphCoreAdapter",
        policy=policy,
        **_builder_options(),
    )

    distribution = descriptor.registration.distribution_spec
    assert distribution is not None
    assert isinstance(distribution.policy, TorchPolicy)
    assert distribution.policy.backend == backend
