"""Contract tests for the low-code PyTorch recipe builder."""

from __future__ import annotations

import pickle
from dataclasses import replace
from typing import Any

import pytest

from tests.support.runtime_versions import RAY_VERSION
from tributo.algorithms import (
    AlgorithmBuilder,
    TorchMetricPlan,
    TorchMetricSpec,
    TorchRecipe,
)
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
from tributo.algorithms.core import AlgorithmPlanner, AlgorithmRegistrationRegistry
from tributo.config import AlgorithmExecutionConfig
from tributo.integrations.algorithm_inputs import IngestionInputResolver
from tributo.integrations.algorithm_inputs.execution_config import (
    algorithm_execution_inputs,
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


@pytest.mark.parametrize(
    ("owner", "section", "options", "error"),
    [
        ("adapter", "iter_torch_batches", {"prefetch_batches": 2}, "RayTorchAdapter"),
        ("adapter", "prepare_model", {"move_to_device": False}, "RayTorchAdapter"),
        (
            "core_recipe",
            "prepare_model",
            {"parallel_strategy": None},
            "parallel_strategy",
        ),
        (
            "core_recipe",
            "prepare_model",
            {"parallel_strategy": "fsdp"},
            "parallel_strategy",
        ),
        ("core_recipe", "prepare_model", {"parallel_strategy": "ddp"}, None),
        ("core_recipe", "iter_torch_batches", {"prefetch_batches": 2}, None),
    ],
)
def test_torch_options_match_loop_owner(owner, section, options, error) -> None:
    descriptor = _descriptor()
    if owner == "adapter":
        distribution = descriptor.registration.distribution_spec
        assert distribution is not None
        descriptor = AlgorithmBuilder.from_torch_adapter(
            **_builder_options(),
            adapter="tests.training.jobs.graph_core_gate_job:GraphCoreAdapter",
            policy=replace(distribution.policy, loop_owner="adapter"),
        )
    registry = AlgorithmRegistrationRegistry()
    registry.register(descriptor.registration)
    resolver = IngestionInputResolver()
    planner = AlgorithmPlanner(registry, {resolver.resolver_id: resolver})
    config = AlgorithmExecutionConfig.model_validate(
        {
            "algorithm": descriptor.name,
            "algorithm_config": {},
            "input": {
                "ingestion": {
                    "source": {"type": "parquet", "path": "/data/train"},
                    "engine": "ray",
                },
                "features": ["x0", "x1"],
                "label": "label",
            },
            "profile": "local",
            "worker_count": 2,
            "ray_options": {"train": {section: options}},
        }
    )
    request, _, context = algorithm_execution_inputs(config)
    if error:
        with pytest.raises(AlgorithmConfigurationError, match=error):
            planner.plan(request, context)
    else:
        assert planner.plan(request, context).ray_options == request.ray_options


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


@pytest.mark.parametrize(
    "name", ["token", "CheckPoint", "model_PATH", "artifact_uri", "source_locator"]
)
def test_stateful_metrics_reject_checkpoint_fields_before_training(name: str) -> None:
    policy = _descriptor().registration.distribution_spec.policy
    specs = {name: TorchMetricSpec("rmse")}
    with pytest.raises(AlgorithmConfigurationError, match="conflicting"):
        replace(policy, stateful_metrics=specs)
    with pytest.raises(AlgorithmConfigurationError, match="conflicting"):
        TorchMetricPlan({"train_loss": "sum_count"}, stateful_metrics=specs)


def test_stateful_metrics_are_explicit_and_round_trip_in_policy() -> None:
    policy = _descriptor().registration.distribution_spec.policy
    legacy = policy.to_dict()
    assert "stateful_metrics" not in legacy
    assert TorchPolicy.from_dict(legacy).to_dict() == legacy
    specs = {"quality": TorchMetricSpec("roc_auc", thresholds=(0.0, 0.5, 1.0))}
    updated = replace(policy, stateful_metrics=specs)
    descriptor = _descriptor(policy=updated)
    distribution = descriptor.registration.distribution_spec
    assert distribution.policy == updated
    assert (
        type(distribution).from_dict(distribution.to_dict()).digest
        == distribution.digest
    )
    assert TorchPolicy.from_dict(updated.to_dict()) == updated
    assert pickle.loads(pickle.dumps(updated)) == updated
    assert pickle.loads(pickle.dumps(policy)) == policy
    assert updated.digest != policy.digest
    assert replace(updated, stateful_metrics={}).digest == policy.digest
    assert (
        replace(
            updated,
            stateful_metrics={"quality": TorchMetricSpec("roc_auc", thresholds=(0.4,))},
        ).digest
        != updated.digest
    )
    with pytest.raises(AlgorithmConfigurationError, match="Core TorchRecipe"):
        replace(updated, loop_owner="adapter")
    with pytest.raises(AlgorithmConfigurationError, match="conflicting"):
        TorchMetricPlan({"val_quality": "sum_count"}, stateful_metrics=specs)
    with pytest.raises(AlgorithmConfigurationError, match="conflicting"):
        replace(policy, stateful_metrics={"train_loss": TorchMetricSpec("rmse")})
    with pytest.raises(AlgorithmConfigurationError):
        TorchPolicy.from_dict(
            {**legacy, "stateful_metrics": {"name": {"kind": "unknown"}}}
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(
            {"kind": "precision", "num_classes": 2, "average": 2}, id="invalid-index"
        ),
        pytest.param(
            {"kind": "f1", "num_classes": 2, "average": True}, id="boolean-index"
        ),
        pytest.param(
            {"kind": "recall", "num_classes": 257, "average": "macro"},
            id="unbounded-classes",
        ),
        pytest.param({"kind": "roc_auc", "thresholds": ()}, id="missing-thresholds"),
        pytest.param(
            {"kind": "roc_auc", "thresholds": (0.5, 0.5)}, id="duplicate-threshold"
        ),
        pytest.param(
            {"kind": "roc_auc", "thresholds": (float("nan"),)},
            id="non-finite-threshold",
        ),
        pytest.param({"kind": "r2", "thresholds": (0.3,)}, id="unexpected-thresholds"),
    ],
)
def test_metric_declarations_reject_ambiguous_or_unbounded_options(
    kwargs: dict[str, Any],
) -> None:
    with pytest.raises(AlgorithmConfigurationError):
        TorchMetricSpec(**kwargs)
