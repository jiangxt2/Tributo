"""Official descriptors for distributed classical algorithms."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

from tributo import __version__ as _VERSION
from tributo.algorithms import AlgorithmBuilder
from tributo.algorithms.api import (
    ContractBinding,
    ContractBindingSet,
    DistributedExactness,
    DistributionSpec,
    EnvironmentSpec,
    ExecutionMode,
    ExecutionProfile,
    IterativeOptimizationPolicy,
    JoblibEstimatorPolicy,
    ParallelEnsemblePolicy,
    QualifiedReference,
    WorkerRange,
    WorkerResources,
)
from tributo.algorithms.builtin.classical.contracts import (
    REALMLP_MAX_ROWS,
    validate_max_iter,
)
from tributo.training.algorithm_spec import (
    AlgorithmSpec,
    Capability,
    DataLoadingMode,
    ProblemType,
    TuneIntermediateReporting,
    TuneObjective,
)

_PACKAGE = "tributo"

_COMPATIBILITY = ">=1.1"
_DEPENDENCIES = (
    "numpy>=2,<3",
    "onnx>=1.16",
    "onnxruntime>=1.20",
    "scikit-learn>=1.4,<2",
    "skl2onnx>=1.17",
    f"tributo=={_VERSION}",
)


def _binding(contract_id: str, digest: str, validator: str) -> ContractBinding:
    return ContractBinding(
        contract_id=contract_id,
        schema_version=1,
        schema_digest=digest * 64,
        validator_ref=QualifiedReference.parse(
            f"tributo.algorithms.builtin.classical.contracts:{validator}"
        ),
    )


def _contracts(
    config_id: str, output_id: str, config_validator: str
) -> ContractBindingSet:
    return ContractBindingSet(
        config=_binding(config_id, "5", config_validator),
        input=_binding(
            "tributo.official.tabular.labeled.v1",
            "2",
            "TabularInputValidator",
        ),
        output=_binding(output_id, "3", "SklearnOutputValidator"),
        coverage=_binding(
            "tributo.official.distributed.coverage.v1",
            "4",
            "DistributedCoverageValidator",
        ),
    )


def _iterative_tune_reporting(
    config: Mapping[str, object],
    metric: str,
    _progress_attr: str,
    distribution: DistributionSpec,
    *,
    reported_metric: str,
) -> TuneIntermediateReporting | None:
    policy = distribution.policy
    if metric != reported_metric or not isinstance(policy, IterativeOptimizationPolicy):
        return None
    return TuneIntermediateReporting(
        max_steps=validate_max_iter(config.get("max_iter", policy.max_rounds)),
        fixed_config_paths=("max_iter",),
    )


def _spec(
    name: str,
    modes: tuple[ExecutionMode, ...],
    config_id: str,
    output_id: str,
) -> AlgorithmSpec:
    iterative = ExecutionMode.ITERATIVE_OPTIMIZATION in modes
    objective = (
        TuneObjective("loss", "min")
        if iterative
        else TuneObjective("train-score", "max")
    )
    return AlgorithmSpec(
        name=name,
        tune_objectives=(objective,),
        iteration_limit_config_key="max_iter" if iterative else None,
        tune_intermediate_reporting=(
            partial(_iterative_tune_reporting, reported_metric=objective.name)
            if iterative
            else None
        ),
        trainer_cls=None,
        version="1.0.0",
        default_config={},
        supported_tasks=("fit",),
        operations=("fit",),
        problem_types=(
            (ProblemType.REGRESSION,)
            if name == "linear_regression"
            else (ProblemType.BINARY_CLASSIFICATION,)
            if name == "logistic_regression"
            else (
                ProblemType.BINARY_CLASSIFICATION,
                ProblemType.MULTI_CLASS_CLASSIFICATION,
                ProblemType.REGRESSION,
            )
        ),
        capabilities=(
            Capability.DISTRIBUTED,
            Capability.EXPORTABLE,
            Capability.TUNABLE,
        ),
        learning_paradigm="supervised",
        model_family=("tree_ensemble" if name in {"random_forest"} else "linear_model"),
        data_modalities=("tabular",),
        lifecycle_kind="batch_fit",
        allowed_execution_modes=tuple(mode.value for mode in modes),
        config_contract_ref=config_id,
        input_contract_ref="tributo.official.tabular.labeled.v1",
        output_contract_ref=output_id,
    )


_ENVIRONMENT = EnvironmentSpec(
    environment_id="tributo.official.classical.v1",
    dependencies=_DEPENDENCIES,
)
_PROFILES = (ExecutionProfile.LOCAL, ExecutionProfile.CLUSTER)
_RESOURCES = WorkerResources(num_cpus=1)
_EXPORTER = "tributo.algorithms.builtin.classical.exporter:export_sklearn_model"

_REALMLP_CONFIG = "tributo.official.realmlp.config.v1"
_REALMLP_INPUT = "tributo.official.realmlp.numeric.v1"
_REALMLP_OUTPUT = "tributo.official.realmlp.onnx.v1"

REALMLP_DESCRIPTOR = AlgorithmBuilder.from_joblib_estimator_recipe(
    spec=AlgorithmSpec(
        name="realmlp",
        trainer_cls=None,
        version="1.0.0",
        supported_tasks=("fit",),
        operations=("fit",),
        extras_group="realmlp",
        data_loading=DataLoadingMode.CANONICAL_TRAINER,
        problem_types=(
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTI_CLASS_CLASSIFICATION,
            ProblemType.REGRESSION,
        ),
        capabilities=(Capability.EXPORTABLE,),
        learning_paradigm="supervised",
        model_family="neural_network",
        data_modalities=("tabular",),
        data_modality=("tabular",),
        lifecycle_kind="batch_fit",
        allowed_execution_modes=(ExecutionMode.JOBLIB_ESTIMATOR.value,),
        config_contract_ref=_REALMLP_CONFIG,
        input_contract_ref=_REALMLP_INPUT,
        output_contract_ref=_REALMLP_OUTPUT,
    ),
    implementation_id="tributo.official.realmlp",
    implementation_version="1.0.0",
    recipe="tributo.algorithms.builtin.classical.realmlp:RealMLPRecipe",
    environment=EnvironmentSpec(
        environment_id="tributo.official.realmlp.v1",
        dependencies=(
            "pytabkit==1.8.0",
            "torch>=2.5",
            "onnx>=1.16",
            "onnxscript>=0.1",
            "onnxruntime>=1.20",
            "scikit-learn>=1.4,<2",
            f"tributo=={_VERSION}",
        ),
    ),
    allowed_config_keys=None,
    supported_worker_range=WorkerRange(1, 1),
    supported_execution_profiles=_PROFILES,
    resources_per_worker=_RESOURCES,
    package_name=_PACKAGE,
    package_version=_VERSION,
    tributo_version_spec=_COMPATIBILITY,
    policy=JoblibEstimatorPolicy(
        n_jobs_parameter="n_threads", max_materialized_rows=REALMLP_MAX_ROWS
    ),
    exporter="tributo.algorithms.builtin.classical.realmlp:export_realmlp",
    flavor_id="onnx-runtime-v1",
    contract_bindings=ContractBindingSet(
        config=_binding(_REALMLP_CONFIG, "6", "RealMLPConfigValidator"),
        input=_binding(_REALMLP_INPUT, "7", "RealMLPInputValidator"),
        output=_binding(_REALMLP_OUTPUT, "3", "SklearnOutputValidator"),
        coverage=_binding(
            "tributo.official.distributed.coverage.v1",
            "4",
            "DistributedCoverageValidator",
        ),
    ),
    is_default=True,
)

RANDOM_FOREST_JOBLIB_DESCRIPTOR = AlgorithmBuilder.from_joblib_estimator_recipe(
    spec=_spec(
        "random_forest",
        (ExecutionMode.JOBLIB_ESTIMATOR, ExecutionMode.PARALLEL_ENSEMBLE),
        "tributo.official.random_forest.config.v1",
        "tributo.official.random_forest.onnx.v1",
    ),
    implementation_id="tributo.official.random_forest.joblib",
    implementation_version="1.0.0",
    recipe=(
        "tributo.algorithms.builtin.classical.random_forest:RandomForestJoblibRecipe"
    ),
    environment=_ENVIRONMENT,
    allowed_config_keys=None,
    supported_worker_range=WorkerRange(1, 256),
    supported_execution_profiles=_PROFILES,
    resources_per_worker=_RESOURCES,
    package_name=_PACKAGE,
    package_version=_VERSION,
    tributo_version_spec=_COMPATIBILITY,
    policy=JoblibEstimatorPolicy(max_materialized_rows=1_000_000),
    exporter=_EXPORTER,
    flavor_id="onnx-runtime-v1",
    contract_bindings=_contracts(
        "tributo.official.random_forest.config.v1",
        "tributo.official.random_forest.onnx.v1",
        "RandomForestJoblibConfigValidator",
    ),
    descriptor_api_version=2,
    is_default=False,
)

RANDOM_FOREST_NATIVE_DESCRIPTOR = AlgorithmBuilder.from_parallel_ensemble(
    spec=_spec(
        "random_forest",
        (ExecutionMode.JOBLIB_ESTIMATOR, ExecutionMode.PARALLEL_ENSEMBLE),
        "tributo.official.random_forest.config.v1",
        "tributo.official.random_forest.onnx.v1",
    ),
    implementation_id="tributo.official.random_forest.native_ensemble",
    implementation_version="1.0.0",
    algorithm="tributo.algorithms.builtin.classical.random_forest:RandomForestEnsemble",
    environment=_ENVIRONMENT,
    allowed_config_keys=None,
    supported_worker_range=WorkerRange(1, 256),
    supported_execution_profiles=_PROFILES,
    resources_per_worker=_RESOURCES,
    package_name=_PACKAGE,
    package_version=_VERSION,
    tributo_version_spec=_COMPATIBILITY,
    policy=ParallelEnsemblePolicy(
        max_units=4096,
        max_retries=1,
        exactness=DistributedExactness.CONDITIONAL,
    ),
    exporter=_EXPORTER,
    flavor_id="onnx-runtime-v1",
    contract_bindings=_contracts(
        "tributo.official.random_forest.config.v1",
        "tributo.official.random_forest.onnx.v1",
        "RandomForestEnsembleConfigValidator",
    ),
    descriptor_api_version=2,
    is_default=True,
)


LOGISTIC_REGRESSION_DESCRIPTOR = AlgorithmBuilder.from_iterative_optimization(
    spec=_spec(
        "logistic_regression",
        (ExecutionMode.ITERATIVE_OPTIMIZATION,),
        "tributo.official.logistic_regression.config.v1",
        "tributo.official.logistic_regression.onnx.v1",
    ),
    implementation_id="tributo.official.logistic_regression.binary_l2",
    implementation_version="1.0.0",
    algorithm=(
        "tributo.algorithms.builtin.classical.logistic_regression:BinaryL2LogisticRegression"
    ),
    environment=_ENVIRONMENT,
    allowed_config_keys=None,
    supported_worker_range=WorkerRange(1, 256),
    supported_execution_profiles=_PROFILES,
    resources_per_worker=_RESOURCES,
    package_name=_PACKAGE,
    package_version=_VERSION,
    tributo_version_spec=_COMPATIBILITY,
    policy=IterativeOptimizationPolicy(
        max_rounds=200,
        checkpoint_interval=1,
        max_retries=1,
    ),
    exporter=_EXPORTER,
    flavor_id="onnx-runtime-v1",
    contract_bindings=_contracts(
        "tributo.official.logistic_regression.config.v1",
        "tributo.official.logistic_regression.onnx.v1",
        "LogisticRegressionConfigValidator",
    ),
    descriptor_api_version=2,
    is_default=True,
)

LINEAR_REGRESSION_DESCRIPTOR = AlgorithmBuilder.from_iterative_optimization(
    spec=_spec(
        "linear_regression",
        (ExecutionMode.ITERATIVE_OPTIMIZATION,),
        "tributo.official.linear_regression.config.v1",
        "tributo.official.linear_regression.onnx.v1",
    ),
    implementation_id="tributo.official.linear_regression.squared_l2",
    implementation_version="1.0.0",
    algorithm=(
        "tributo.algorithms.builtin.classical.linear_regression:DistributedLinearRegression"
    ),
    environment=_ENVIRONMENT,
    allowed_config_keys=None,
    supported_worker_range=WorkerRange(1, 256),
    supported_execution_profiles=_PROFILES,
    resources_per_worker=_RESOURCES,
    package_name=_PACKAGE,
    package_version=_VERSION,
    tributo_version_spec=_COMPATIBILITY,
    policy=IterativeOptimizationPolicy(
        max_rounds=200,
        checkpoint_interval=1,
        max_retries=1,
    ),
    exporter=_EXPORTER,
    flavor_id="onnx-runtime-v1",
    contract_bindings=_contracts(
        "tributo.official.linear_regression.config.v1",
        "tributo.official.linear_regression.onnx.v1",
        "LinearRegressionConfigValidator",
    ),
    descriptor_api_version=2,
    is_default=True,
)

__all__ = [
    "LINEAR_REGRESSION_DESCRIPTOR",
    "LOGISTIC_REGRESSION_DESCRIPTOR",
    "RANDOM_FOREST_JOBLIB_DESCRIPTOR",
    "RANDOM_FOREST_NATIVE_DESCRIPTOR",
    "REALMLP_DESCRIPTOR",
]
