"""Descriptor for official built-in distributed XGBoost."""

from __future__ import annotations

from collections.abc import Mapping

from tributo import __version__ as _VERSION
from tributo.algorithms import AlgorithmBuilder
from tributo.algorithms.api import (
    ContractBinding,
    ContractBindingSet,
    DistributionSpec,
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
from tributo.exceptions import JobConfigurationError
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


def _available_tune_objectives(
    config: Mapping[str, object], search_paths: frozenset[str]
) -> tuple[str, ...]:
    blocked = search_paths.intersection(
        {
            "model",
            "model.objective",
            "model.eval_metric",
            "model.disable_default_eval_metric",
        }
    )
    if blocked:
        raise JobConfigurationError(
            "XGBoost Tune search cannot vary metric settings: "
            + ", ".join(sorted(blocked))
        )
    model = config.get("model", {})
    if not isinstance(model, Mapping):
        return ()
    configured = model.get("eval_metric")
    metrics: tuple[str, ...]
    if isinstance(configured, str):
        metrics = (configured,)
    elif isinstance(configured, (tuple, list)) and configured:
        metrics = tuple(name for name in configured if isinstance(name, str))
    elif configured is None or configured == () or configured == []:
        if model.get("disable_default_eval_metric", False) not in (False, "0", "false"):
            return ()
        objective = model.get("objective", "reg:squarederror")
        if not isinstance(objective, str):
            return ()
        default_metric = {
            "reg:squarederror": "rmse",
            "binary:logistic": "logloss",
            "multi:softprob": "mlogloss",
            "multi:softmax": "mlogloss",
        }.get(objective)
        metrics = (default_metric,) if default_metric else ()
    else:
        return ()
    return tuple(
        f"{role}-{name}" for role in ("train", "validation") for name in metrics
    )


def _tune_intermediate_reporting(
    config: Mapping[str, object],
    metric: str,
    progress_attr: str,
    _distribution: DistributionSpec,
) -> TuneIntermediateReporting | None:
    if progress_attr != "training_rounds" or metric not in _available_tune_objectives(
        config, frozenset()
    ):
        return None
    training = config.get("training", {})
    if not isinstance(training, Mapping):
        return None
    rounds = training.get("num_rounds", 10)
    interval = training.get("checkpoint_interval_rounds", 0)
    patience = training.get("early_stopping_rounds")
    if patience is not None and (
        type(patience) is not int or type(interval) is not int or interval > patience
    ):
        return None
    return TuneIntermediateReporting(
        max_steps=rounds,
        first_report=interval,
        fixed_config_paths=(
            "training.num_rounds",
            "training.checkpoint_interval_rounds",
            "training.early_stopping_rounds",
            "model.eval_metric",
        ),
    )


_SPEC = AlgorithmSpec(
    automatic_tuning="trainer",
    name="xgboost",
    tune_objectives=(
        *_TRAIN_OBJECTIVES,
        TuneObjective("validation-logloss", "min", "validation"),
        TuneObjective("validation-mlogloss", "min", "validation"),
        TuneObjective("validation-rmse", "min", "validation"),
        TuneObjective("validation-auc", "max", "validation"),
    ),
    tune_native_metrics="model.eval_metric",
    tune_available_objectives=_available_tune_objectives,
    tune_intermediate_reporting=_tune_intermediate_reporting,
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
