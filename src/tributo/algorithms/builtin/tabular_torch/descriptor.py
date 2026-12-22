"""Descriptors for official dense DNN and PU TorchRecipe algorithms."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from tributo import __version__ as _VERSION
from tributo.algorithms import AlgorithmBuilder
from tributo.algorithms.api import (
    ContractBinding,
    ContractBindingSet,
    DistributionSpec,
    EnvironmentSpec,
    ExecutionMode,
    ExecutionProfile,
    MetricReduction,
    QualifiedReference,
    SingleStageTorchPlan,
    TorchDatasetRoute,
    TorchPolicy,
    TorchStageSpec,
    WorkerRange,
    WorkerResources,
)
from tributo.algorithms.builtin.tabular_torch.contracts import (
    DNNTensorInputValidator,
    DNNTorchBundleOutputValidator,
    DNNTorchCoverageValidator,
    PUConfigValidator,
    PUCoverageValidator,
    PUTensorInputValidator,
    PUTorchBundleOutputValidator,
    TabularTorchConfigValidator,
)
from tributo.training.algorithm_spec import (
    AlgorithmSpec,
    Capability,
    DataLoadingMode,
    ProblemType,
    ResourceHints,
    TuneIntermediateReporting,
    TuneObjective,
)

_PACKAGE = "tributo"

_ROOT = Path(__file__).resolve().parent


def _code_digest(filename: str) -> str:
    return hashlib.sha256((_ROOT / filename).read_bytes()).hexdigest()


def _binding(
    contract_id: str, validator: type[Any], *, version: int | None = None
) -> ContractBinding:
    return ContractBinding(
        contract_id=contract_id,
        schema_version=version or 2,
        schema_digest=str(validator.schema_digest),
        validator_ref=QualifiedReference.parse(
            f"tributo.algorithms.builtin.tabular_torch.contracts:{validator.__name__}"
        ),
    )


def _tune_intermediate_reporting(
    config: Mapping[str, object],
    metric: str,
    _progress_attr: str,
    distribution: DistributionSpec,
) -> TuneIntermediateReporting | None:
    policy = distribution.policy
    if (
        metric != "train_loss"
        or not isinstance(policy, TorchPolicy)
        or policy.loop_owner != "core_recipe"
    ):
        return None
    training = config.get("training", {})
    if not isinstance(training, Mapping):
        return None
    return TuneIntermediateReporting(
        max_steps=training.get("epochs", 1),
        fixed_config_paths=("training.epochs",),
    )


def _spec(name: str, *, pu: bool) -> AlgorithmSpec:
    quality_metric = "observed_positive_recall" if pu else "accuracy"
    return AlgorithmSpec(
        name=name,
        tune_objectives=(
            TuneObjective("train_loss", "min"),
            TuneObjective("val_loss", "min", "val"),
            TuneObjective(quality_metric, "max"),
            TuneObjective(f"val_{quality_metric}", "max", "val"),
        ),
        tune_intermediate_reporting=_tune_intermediate_reporting,
        trainer_cls=None,
        version="1.0.0",
        default_config={},
        supported_tasks=("fit",),
        operations=("fit",),
        resource_hints=ResourceHints(gpu_required=False),
        extras_group="pu" if pu else "dnn",
        problem_types=(
            (ProblemType.PU_LEARNING,) if pu else (ProblemType.BINARY_CLASSIFICATION,)
        ),
        data_loading=DataLoadingMode.CANONICAL_TRAINER,
        learning_paradigm="positive_unlabeled" if pu else "supervised",
        model_family="deep_neural_network",
        data_modalities=("tabular",),
        lifecycle_kind="bounded_training",
        capabilities=(
            Capability.TUNABLE,
            Capability.EXPORTABLE,
            Capability.DISTRIBUTED,
        ),
        allowed_execution_modes=(ExecutionMode.RAY_TRAIN_TORCH.value,),
        config_contract_ref=f"tributo.algorithm-config.{name}.v1",
        input_contract_ref=(
            "tributo.official.pu.named-tensor.v2"
            if pu
            else "tributo.official.dnn.named-tensor.v2"
        ),
        output_contract_ref=(f"tributo.official.{name}.onnx-bundle.v2"),
    )


def _policy(*, pu: bool) -> TorchPolicy:
    routes = (
        TorchDatasetRoute("train", "split_exact", True, 1, 1, "reject"),
        TorchDatasetRoute("val", "split_exact", False, 1, 0, "zero_contribution"),
        TorchDatasetRoute("test", "split_exact", False, 1, 0, "zero_contribution"),
    )
    metrics = (
        {"observed_positive_recall": MetricReduction.SUM_COUNT}
        if pu
        else {"accuracy": MetricReduction.SUM_COUNT}
    )
    metrics["train_loss"] = MetricReduction.SUM_COUNT
    policy_kwargs: dict[str, object] = {
        "torch_runtime_api_version": 1,
        "loop_owner": "core_recipe",
        "parallelism_id": "torch.ddp.replicated",
        "dataset_routing": routes,
        "execution_plan": SingleStageTorchPlan(
            stage=TorchStageSpec(
                "train",
                ("train", "val", "test"),
            )
        ),
        "state_layout": "replicated",
        "metric_reducers": metrics,
        "backend": "auto",
    }
    if pu:
        policy_kwargs.update(
            {
                "global_loss_reducer_ref": "tributo.algorithms.builtin.tabular_torch.pu_reducer:PUGlobalLossReducer",
                "global_loss_reducer_api_version": 1,
                "global_loss_reducer_code_digest": _code_digest("pu_reducer.py"),
                "composite_loss_schema_id": "tributo.official.tabular_torch.pu-risk-components.v1",
            }
        )
    return cast(TorchPolicy, cast(Any, TorchPolicy)(**policy_kwargs))


def _contracts(*, pu: bool) -> ContractBindingSet:
    if pu:
        return ContractBindingSet(
            config=_binding(
                "tributo.algorithm-config.pu.v1", PUConfigValidator, version=1
            ),
            input=_binding(
                "tributo.official.pu.named-tensor.v2", PUTensorInputValidator
            ),
            output=_binding(
                "tributo.official.pu.onnx-bundle.v2", PUTorchBundleOutputValidator
            ),
            coverage=_binding(
                "tributo.official.pu.torch-coverage.v2", PUCoverageValidator
            ),
        )
    return ContractBindingSet(
        config=_binding(
            "tributo.algorithm-config.dnn.v1", TabularTorchConfigValidator, version=1
        ),
        input=_binding("tributo.official.dnn.named-tensor.v2", DNNTensorInputValidator),
        output=_binding(
            "tributo.official.dnn.onnx-bundle.v2", DNNTorchBundleOutputValidator
        ),
        coverage=_binding(
            "tributo.official.dnn.torch-coverage.v2", DNNTorchCoverageValidator
        ),
    )


_ENVIRONMENT = EnvironmentSpec(
    environment_id="tributo.official.tabular-torch.v2",
    dependencies=(
        "onnx>=1.16",
        "onnxruntime>=1.20",
        "torch>=2.5",
        f"tributo=={_VERSION}",
    ),
)

_DNN_SPEC = _spec("dnn", pu=False)
_PU_SPEC = _spec("pu", pu=True)

DNN_DESCRIPTOR = AlgorithmBuilder.from_torch(
    spec=_DNN_SPEC,
    implementation_id="tributo.official.tabular_torch.dnn",
    implementation_version="2.0.0",
    recipe="tributo.algorithms.builtin.tabular_torch.recipe:DNNRecipe",
    environment=_ENVIRONMENT,
    metric_reducers={"accuracy": MetricReduction.SUM_COUNT},
    supported_worker_range=WorkerRange(2, 64),
    allow_single_worker_fit_only=True,
    supported_execution_profiles=(ExecutionProfile.LOCAL, ExecutionProfile.CLUSTER),
    resources_per_worker=WorkerResources(num_cpus=1),
    package_name=_PACKAGE,
    package_version=_VERSION,
    tributo_version_spec=">=1.1",
    stability="stable",
    tested=True,
    supported=True,
    validated_execution_profiles=(ExecutionProfile.CLUSTER,),
    limitations=("scoped_stable_profile",),
    policy=_policy(pu=False),
    code_digest=_code_digest("recipe.py"),
    contract_bindings=_contracts(pu=False),
    delegate_config=True,
    tune_config_sections=("model", "optimizer", "training"),
    descriptor_api_version=2,
    is_default=True,
)

PU_DESCRIPTOR = AlgorithmBuilder.from_torch(
    spec=_PU_SPEC,
    implementation_id="tributo.official.tabular_torch.pu",
    implementation_version="2.0.0",
    recipe="tributo.algorithms.builtin.tabular_torch.recipe:PURecipe",
    environment=_ENVIRONMENT,
    metric_reducers={"observed_positive_recall": MetricReduction.SUM_COUNT},
    supported_worker_range=WorkerRange(2, 64),
    allow_single_worker_fit_only=True,
    supported_execution_profiles=(ExecutionProfile.LOCAL, ExecutionProfile.CLUSTER),
    resources_per_worker=WorkerResources(num_cpus=1),
    package_name=_PACKAGE,
    package_version=_VERSION,
    tributo_version_spec=">=1.1",
    stability="stable",
    tested=True,
    supported=True,
    validated_execution_profiles=(ExecutionProfile.CLUSTER,),
    limitations=("scoped_stable_profile",),
    policy=_policy(pu=True),
    code_digest=_code_digest("recipe.py"),
    contract_bindings=_contracts(pu=True),
    delegate_config=True,
    tune_config_sections=("loss", "model", "optimizer", "training"),
    descriptor_api_version=2,
    is_default=True,
)

__all__ = ["DNN_DESCRIPTOR", "PU_DESCRIPTOR"]
