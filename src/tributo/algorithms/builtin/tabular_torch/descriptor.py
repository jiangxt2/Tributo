"""Descriptors for official dense DNN and PU TorchRecipe algorithms."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tributo import __version__ as _VERSION
from tributo.algorithms import AlgorithmBuilder
from tributo.algorithms.api import (
    ContractBinding,
    ContractBindingSet,
    DistributedAlgorithmDescriptor,
    DistributionSpec,
    EnvironmentSpec,
    ExecutionMode,
    ExecutionProfile,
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
from tributo.algorithms.builtin.tabular_torch.recipe import (
    DNNRecipe,
    DNNRegressionRecipe,
    PURecipe,
    _BaseDenseRecipe,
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


def _spec(
    name: str, quality_metric: str, contracts: ContractBindingSet, *, pu: bool
) -> AlgorithmSpec:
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
        extras_group=name,
        problem_types=(
            (ProblemType.PU_LEARNING,)
            if pu
            else (ProblemType.BINARY_CLASSIFICATION, ProblemType.REGRESSION)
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
        config_contract_ref=contracts.config.contract_id,
        input_contract_ref=contracts.input.contract_id,
        output_contract_ref=contracts.output.contract_id,
    )


def _policy(recipe: type[_BaseDenseRecipe]) -> TorchPolicy:
    pu = recipe is PURecipe
    routes = (
        TorchDatasetRoute("train", "split_exact", True, 1, 1, "reject"),
        TorchDatasetRoute("val", "split_exact", False, 1, 0, "zero_contribution"),
        TorchDatasetRoute("test", "split_exact", False, 1, 0, "zero_contribution"),
    )
    return TorchPolicy(
        torch_runtime_api_version=1,
        loop_owner="core_recipe",
        parallelism_id="torch.ddp.replicated",
        dataset_routing=routes,
        execution_plan=SingleStageTorchPlan(
            stage=TorchStageSpec("train", ("train", "val", "test"))
        ),
        state_layout="replicated",
        metric_reducers=recipe.metric_reducers(),
        backend="auto",
        global_loss_reducer_ref=(
            "tributo.algorithms.builtin.tabular_torch.pu_reducer:PUGlobalLossReducer"
            if pu
            else None
        ),
        global_loss_reducer_api_version=1 if pu else None,
        global_loss_reducer_code_digest=_code_digest("pu_reducer.py") if pu else None,
        composite_loss_schema_id=PURecipe.component_schema_id if pu else None,
    )


def _contracts(name: str, *, pu: bool) -> ContractBindingSet:
    return ContractBindingSet(
        config=_binding(
            f"tributo.algorithm-config.{name}.v1",
            PUConfigValidator if pu else TabularTorchConfigValidator,
            version=1,
        ),
        input=_binding(
            f"tributo.official.{name}.named-tensor.v2",
            PUTensorInputValidator if pu else DNNTensorInputValidator,
        ),
        output=_binding(
            f"tributo.official.{name}.onnx-bundle.v2",
            PUTorchBundleOutputValidator if pu else DNNTorchBundleOutputValidator,
        ),
        coverage=_binding(
            f"tributo.official.{name}.torch-coverage.v2",
            PUCoverageValidator if pu else DNNTorchCoverageValidator,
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


def _descriptor(
    name: str, recipe: type[_BaseDenseRecipe]
) -> DistributedAlgorithmDescriptor:
    pu = recipe is PURecipe
    regression = recipe is DNNRegressionRecipe
    contracts = _contracts(name, pu=pu)
    # Both DNN implementations share one algorithm spec and select their own policy.
    quality_metric = PURecipe.quality_metric if pu else DNNRecipe.quality_metric
    implementation_id = f"tributo.official.tabular_torch.{name}"
    return AlgorithmBuilder.from_torch(
        spec=_spec(name, quality_metric, contracts, pu=pu),
        implementation_id=f"{implementation_id}.regression"
        if regression
        else implementation_id,
        implementation_version="2.0.0",
        recipe=f"{recipe.__module__}:{recipe.__name__}",
        environment=_ENVIRONMENT,
        supported_worker_range=WorkerRange(2, 64),
        allow_single_worker_fit_only=True,
        supported_execution_profiles=(ExecutionProfile.LOCAL, ExecutionProfile.CLUSTER),
        resources_per_worker=WorkerResources(num_cpus=1),
        package_name=_PACKAGE,
        package_version=_VERSION,
        tributo_version_spec=">=1.1",
        stability="alpha" if regression else "stable",
        tested=not regression,
        supported=not regression,
        validated_execution_profiles=() if regression else (ExecutionProfile.CLUSTER,),
        limitations=() if regression else ("scoped_stable_profile",),
        policy=_policy(recipe),
        code_digest=_code_digest("recipe.py"),
        contract_bindings=contracts,
        delegate_config=True,
        tune_config_sections=("loss", "model", "optimizer", "training")
        if pu
        else ("model", "optimizer", "training"),
        descriptor_api_version=2,
        is_default=not regression,
    )


DNN_DESCRIPTOR = _descriptor("dnn", DNNRecipe)
DNN_REGRESSION_DESCRIPTOR = _descriptor("dnn", DNNRegressionRecipe)
PU_DESCRIPTOR = _descriptor("pu", PURecipe)

__all__ = ["DNN_DESCRIPTOR", "DNN_REGRESSION_DESCRIPTOR", "PU_DESCRIPTOR"]
