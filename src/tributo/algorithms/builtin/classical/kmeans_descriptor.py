"""Descriptors for the official KMeans algorithms."""

from __future__ import annotations

from functools import partial

from tributo import __version__ as _VERSION
from tributo.algorithms import AlgorithmBuilder
from tributo.algorithms.api import (
    ContractBinding,
    ContractBindingSet,
    DistributedExactness,
    DistributionStrategy,
    EnvironmentSpec,
    ExecutionMode,
    ExecutionProfile,
    IterativeOptimizationPolicy,
    QualifiedReference,
    WorkerRange,
    WorkerResources,
)
from tributo.algorithms.builtin.classical.descriptors import _iterative_tune_reporting
from tributo.training.algorithm_spec import (
    AlgorithmSpec,
    Capability,
    DataLoadingMode,
    ProblemType,
    TuneObjective,
)

_PACKAGE = "tributo"

_INPUT = "tributo.official.tabular.unlabeled_dense.v1"
_OUTPUT = "tributo.official.unsupervised.kmeans.clustering.v1"
_COVERAGE = "tributo.official.distributed.coverage.v1"


def _binding(contract_id: str, digest: str, validator: str) -> ContractBinding:
    return ContractBinding(
        contract_id=contract_id,
        schema_version=1,
        schema_digest=digest * 64,
        validator_ref=QualifiedReference.parse(
            f"tributo.algorithms.builtin.classical.unsupervised_contracts:{validator}"
        ),
    )


def _spec(name: str) -> AlgorithmSpec:
    objective = TuneObjective("inertia", "min")
    return AlgorithmSpec(
        name=name,
        tune_objectives=(objective,),
        iteration_limit_config_key="max_iter",
        tune_intermediate_reporting=partial(
            _iterative_tune_reporting, reported_metric=objective.name
        ),
        trainer_cls=None,
        version="1.0.0",
        default_config={"n_clusters": 8},
        supported_tasks=("fit",),
        operations=("fit",),
        data_loading=DataLoadingMode.CANONICAL_DRIVER,
        capabilities=(
            Capability.DISTRIBUTED,
            Capability.EXPORTABLE,
            Capability.TUNABLE,
        ),
        problem_types=(ProblemType.CLUSTERING,),
        learning_paradigm="unsupervised",
        model_family="centroid_clustering",
        data_modalities=("tabular",),
        lifecycle_kind="batch_fit",
        allowed_execution_modes=(ExecutionMode.ITERATIVE_OPTIMIZATION.value,),
        config_contract_ref=f"tributo.official.unsupervised.{name}.config.v1",
        input_contract_ref=_INPUT,
        output_contract_ref=_OUTPUT,
    )


def _descriptor(
    spec: AlgorithmSpec,
    implementation_id: str,
    implementation: str,
    exactness: DistributedExactness,
) -> object:
    return AlgorithmBuilder.from_distributed_algorithm(
        spec=spec,
        implementation_id=implementation_id,
        implementation_version="1.0.0",
        implementation=implementation,
        executable_factory="tributo.algorithms.builtin.classical.kmeans:create_algorithm",
        distribution=_PACKAGE,
        framework="numpy",
        environment=EnvironmentSpec(
            environment_id="tributo.official.classical.unsupervised.v1",
            dependencies=(
                "numpy>=2,<3",
                "onnx>=1.16",
                "onnxruntime>=1.20",
                f"tributo=={_VERSION}",
            ),
        ),
        allowed_config_keys=None,
        strategy=DistributionStrategy.RAY_ITERATIVE_OPTIMIZATION,
        supported_worker_range=WorkerRange(1, 1024),
        supported_execution_profiles=(ExecutionProfile.LOCAL, ExecutionProfile.CLUSTER),
        resources_per_worker=WorkerResources(num_cpus=1),
        policy=IterativeOptimizationPolicy(
            max_rounds=100,
            checkpoint_interval=10,
            max_retries=1,
            exactness=exactness,
        ),
        package_name=_PACKAGE,
        package_version=_VERSION,
        tributo_version_spec=">=1.1",
        exporter="tributo.algorithms.builtin.classical.unsupervised_exporter:export_kmeans_model",
        flavor_id="onnx-runtime-v1",
        contract_bindings=ContractBindingSet(
            config=_binding(
                spec.config_contract_ref or "", "6", "KMeansConfigValidator"
            ),
            input=_binding(_INPUT, "7", "UnlabeledDenseInputValidator"),
            output=_binding(_OUTPUT, "9", "KMeansOutputValidator"),
            coverage=_binding(_COVERAGE, "a", "UnsupervisedCoverageValidator"),
        ),
        descriptor_api_version=2,
        is_default=True,
    )


KMEANS_DESCRIPTOR = _descriptor(
    _spec("kmeans"),
    "tributo.official.classical.kmeans.iterative",
    "tributo.algorithms.builtin.classical.kmeans:DistributedKMeans",
    DistributedExactness.EXACT,
)


__all__ = ["KMEANS_DESCRIPTOR"]
