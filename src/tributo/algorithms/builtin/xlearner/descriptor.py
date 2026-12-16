"""Descriptor for official distributed five-stage X-Learner."""

from __future__ import annotations

from tributo import __version__ as _VERSION
from tributo.algorithms import AlgorithmBuilder
from tributo.algorithms.api import (
    ContractBinding,
    ContractBindingSet,
    DistributionStrategy,
    EnvironmentSpec,
    ExecutionMode,
    ExecutionProfile,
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

STAGES = ("mu0", "mu1", "tau0", "tau1", "propensity")

_PACKAGE = "tributo"


def _binding(contract_id: str, digest: str, validator: str) -> ContractBinding:
    return ContractBinding(
        contract_id=contract_id,
        schema_version=1,
        schema_digest=digest * 64,
        validator_ref=QualifiedReference.parse(
            f"tributo.algorithms.builtin.xlearner.contracts:{validator}"
        ),
    )


_SPEC = AlgorithmSpec(
    name="x_learner",
    tune_objectives=(
        TuneObjective("oof-auuc", "max"),
        TuneObjective("oof-qini", "max"),
    ),
    trainer_cls=None,
    version="1.0.0",
    default_config={},
    resource_hints=ResourceHints(gpu_required=False),
    extras_group="xlearner",
    problem_types=(ProblemType.CAUSAL_EFFECT_ESTIMATION,),
    data_modality=("tabular",),
    capabilities=(Capability.DISTRIBUTED, Capability.EXPORTABLE, Capability.TUNABLE),
    data_loading=DataLoadingMode.LEGACY_DRIVER,
    operations=("fit",),
    learning_paradigm="causal_meta_learner",
    model_family="x_learner",
    data_modalities=("tabular",),
    lifecycle_kind="causal_estimate",
    allowed_execution_modes=(ExecutionMode.FRAMEWORK_NATIVE.value,),
    config_contract_ref="tributo.x_learner.config.v1",
    input_contract_ref="tributo.causal.binary_tabular.v1",
    output_contract_ref="tributo.causal.x_learner_bundle.v1",
)

X_LEARNER_DESCRIPTOR = AlgorithmBuilder.from_distributed_algorithm(
    spec=_SPEC,
    implementation_id="tributo.official.causal_xlearner.xgboost",
    implementation_version="1.0.0",
    implementation="tributo.algorithms.builtin.xlearner.algorithm:DistributedXLearner",
    executable_factory="tributo.algorithms.builtin.xlearner.algorithm:create_algorithm",
    distribution=_PACKAGE,
    framework="xgboost",
    environment=EnvironmentSpec(
        environment_id="tributo.official.causal-xlearner.v1",
        dependencies=(
            "onnx>=1.16",
            "onnxmltools>=1.13",
            "onnxruntime>=1.20",
            f"tributo=={_VERSION}",
        ),
        dependency_alternatives=(("xgboost>=2.1,<4", "xgboost-cpu>=2.1,<4"),),
    ),
    allowed_config_keys=None,
    strategy=DistributionStrategy.FRAMEWORK_NATIVE,
    supported_worker_range=WorkerRange(1, 128),
    supported_execution_profiles=(ExecutionProfile.LOCAL, ExecutionProfile.CLUSTER),
    resources_per_worker=WorkerResources(num_cpus=1),
    policy=FrameworkNativePolicy(
        framework="xgboost-x-learner",
        evidence_collector_ref=(
            "tributo.algorithms.builtin.xlearner.algorithm:"
            "DistributedXLearner.collect_evidence"
        ),
        component_stages=STAGES,
        cross_fitted_preprocessing=True,
    ),
    package_name=_PACKAGE,
    package_version=_VERSION,
    tributo_version_spec=">=1.1",
    exporter="tributo.algorithms.builtin.xlearner.exporter:export_result",
    flavor_id="official-x-learner-v1",
    contract_bindings=ContractBindingSet(
        config=_binding(
            _SPEC.config_contract_ref or "", "6", "XLearnerConfigValidator"
        ),
        input=_binding(_SPEC.input_contract_ref or "", "2", "XLearnerInputValidator"),
        output=_binding(
            _SPEC.output_contract_ref or "", "3", "XLearnerOutputValidator"
        ),
        coverage=_binding(
            "tributo.official.x-learner.stage-coverage.v1",
            "4",
            "XLearnerCoverageValidator",
        ),
    ),
    descriptor_api_version=2,
    is_default=True,
)

__all__ = ["X_LEARNER_DESCRIPTOR"]
