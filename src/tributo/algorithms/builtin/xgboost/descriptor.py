"""Descriptor for official built-in distributed XGBoost."""

from __future__ import annotations

from collections.abc import Mapping

from tributo import __version__ as _VERSION
from tributo.algorithms import AlgorithmBuilder
from tributo.algorithms.api import (
    ContractBinding,
    ContractBindingSet,
    DistributionStrategy,
    EnvironmentSpec,
    ExecutionMode,
    ExecutionProfile,
    FrameworkNativeInputRoute,
    FrameworkNativePolicy,
    QualifiedReference,
    WorkerRange,
    WorkerResources,
)
from tributo.training.algorithm_spec import (
    AlgorithmSpec,
    Capability,
    DataLoadingMode,
    ProblemType,
    ResourceHints,
    TuneObjective,
)

_PACKAGE = "tributo"


def _binding(contract_id: str, digest: str, validator: str) -> ContractBinding:
    return ContractBinding(
        contract_id=contract_id,
        schema_version=1,
        schema_digest=digest * 64,
        validator_ref=QualifiedReference.parse(
            f"tributo.algorithms.builtin.xgboost.contracts:{validator}"
        ),
    )


_TRAIN_OBJECTIVES = (
    TuneObjective("train-rmse", "min"),
    TuneObjective("train-logloss", "min"),
    TuneObjective("train-mlogloss", "min"),
    TuneObjective("train-auc", "max"),
)


def _default_tune_objective(
    config: Mapping[str, object], search_paths: frozenset[str]
) -> str | None:
    if search_paths.intersection(
        {
            "model",
            "model.objective",
            "model.eval_metric",
            "model.disable_default_eval_metric",
        }
    ):
        return None
    model = config.get("model", {})
    if not isinstance(model, Mapping):
        return None
    configured = model.get("eval_metric")
    if configured is not None:
        if isinstance(configured, (tuple, list)):
            configured = configured[0] if configured else None
        if not isinstance(configured, str):
            return None
        name = f"train-{configured}"
        return (
            name
            if any(objective.name == name for objective in _TRAIN_OBJECTIVES)
            else None
        )
    if model.get("disable_default_eval_metric", False) not in (False, "0", "false"):
        return None
    objective = model.get("objective", "reg:squarederror")
    if not isinstance(objective, str):
        return None
    return {
        "reg:squarederror": "train-rmse",
        "binary:logistic": "train-logloss",
        "multi:softprob": "train-mlogloss",
        "multi:softmax": "train-mlogloss",
    }.get(objective)


_SPEC = AlgorithmSpec(
    name="xgboost",
    tune_objectives=(
        *_TRAIN_OBJECTIVES,
        TuneObjective("validation-logloss", "min", "validation"),
        TuneObjective("validation-mlogloss", "min", "validation"),
        TuneObjective("validation-rmse", "min", "validation"),
        TuneObjective("validation-auc", "max", "validation"),
    ),
    tune_native_metrics="model.eval_metric",
    tune_default_objective=_default_tune_objective,
    trainer_cls=None,
    version="1.0.0",
    default_config={},
    resource_hints=ResourceHints(gpu_required=False),
    extras_group="xgboost",
    problem_types=(
        ProblemType.BINARY_CLASSIFICATION,
        ProblemType.MULTI_CLASS_CLASSIFICATION,
        ProblemType.REGRESSION,
    ),
    data_modality=("tabular",),
    capabilities=(
        Capability.TUNABLE,
        Capability.EXPORTABLE,
        Capability.DISTRIBUTED,
    ),
    data_loading=DataLoadingMode.CANONICAL_DRIVER,
    operations=("fit",),
    learning_paradigm="supervised",
    model_family="gradient_boosted_trees",
    data_modalities=("tabular",),
    lifecycle_kind="bounded_training",
    allowed_execution_modes=(ExecutionMode.FRAMEWORK_NATIVE.value,),
    config_contract_ref="tributo.algorithm-config.xgboost.v1",
    input_contract_ref="tributo.algorithm-input.ray-tabular.v1",
    output_contract_ref="tributo.algorithm-result.execution-only.v1",
)

XGBOOST_DESCRIPTOR = AlgorithmBuilder.from_distributed_algorithm(
    spec=_SPEC,
    implementation_id="tributo.official.boosting.xgboost",
    implementation_version="1.0.0",
    implementation="tributo.algorithms.builtin.xgboost.algorithm:DistributedXGBoost",
    executable_factory="tributo.algorithms.builtin.xgboost.algorithm:create_algorithm",
    distribution=_PACKAGE,
    framework="xgboost",
    environment=EnvironmentSpec(
        environment_id="tributo.official.boosting.v1",
        dependencies=(
            "onnxmltools>=1.13",
            "scikit-learn>=1.4,<2",
            f"tributo=={_VERSION}",
        ),
        dependency_alternatives=(("xgboost>=2.1,<4", "xgboost-cpu>=2.1,<4"),),
    ),
    allowed_config_keys=None,
    strategy=DistributionStrategy.FRAMEWORK_NATIVE,
    supported_worker_range=WorkerRange(1, 1024),
    supported_execution_profiles=(ExecutionProfile.LOCAL, ExecutionProfile.CLUSTER),
    resources_per_worker=WorkerResources(num_cpus=1),
    policy=FrameworkNativePolicy(
        framework="xgboost-rabit",
        evidence_collector_ref=(
            "tributo.algorithms.builtin.xgboost.algorithm:DistributedXGBoost.collect_evidence"
        ),
        input_routes=(
            FrameworkNativeInputRoute("train", "partitioned"),
            FrameworkNativeInputRoute("validation", "partitioned", required=False),
        ),
    ),
    package_name=_PACKAGE,
    package_version=_VERSION,
    tributo_version_spec=">=1.2",
    exporter="tributo.algorithms.builtin.xgboost.algorithm:export_result",
    flavor_id="onnx-runtime-v1",
    contract_bindings=ContractBindingSet(
        config=_binding(_SPEC.config_contract_ref or "", "1", "XGBoostConfigValidator"),
        input=_binding(_SPEC.input_contract_ref or "", "2", "XGBoostInputValidator"),
        output=_binding(_SPEC.output_contract_ref or "", "3", "XGBoostOutputValidator"),
        coverage=_binding(
            "tributo.official.xgboost.coverage.v1",
            "4",
            "XGBoostCoverageValidator",
        ),
    ),
    descriptor_api_version=2,
    tune_config_sections=("model", "training"),
    is_default=True,
)

__all__ = ["XGBOOST_DESCRIPTOR"]
