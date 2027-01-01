"""TabICLv2 has one complete context, regardless of prediction parallelism."""

from collections.abc import Mapping
from typing import Any

from tributo import __version__
from tributo.algorithms import AlgorithmBuilder
from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    ContractBinding,
    ContractBindingSet,
    EnvironmentSpec,
    ExecutionMode,
    ExecutionProfile,
    JoblibEstimatorPolicy,
    QualifiedReference,
    WorkerRange,
    WorkerResources,
)
from tributo.algorithms.builtin.classical.contracts import (
    ClassicalConfigValidator,
    TabularInputValidator,
)
from tributo.training.algorithm_spec import AlgorithmSpec, Capability, ProblemType

MAX_ROWS = 1024
MAX_FEATURES = 16
CACHE_ROWS = 128
CACHE_FEATURES = 8
_MODULE = "tributo.algorithms.builtin.tabicl"
_CONFIG = "tributo.official.tabicl.config.v1"
_OUTPUT = "tributo.official.tabicl.native.v1"


class TabICLConfigValidator(ClassicalConfigValidator):
    """Allow only parameters with a bounded, offline execution path."""

    schema_digest = "6" * 64
    _ALLOWED = {
        "task",
        "output",
        "runtime",
        "max_context_rows",
        "materialization_budget",
        "kv_cache",
        "n_estimators",
        "random_state",
    }

    def _normalize(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        config = dict(super()._normalize(value))
        max_rows = CACHE_ROWS if config.get("kv_cache") else MAX_ROWS
        config.setdefault("max_context_rows", max_rows)
        for key, limit in (("max_context_rows", max_rows), ("n_estimators", 2)):
            number = config.get(key, limit)
            if type(number) is not int or not 1 <= number <= limit:
                raise AlgorithmConfigurationError(
                    f"{key} must be an integer between 1 and {limit}"
                )
        if type(config.get("kv_cache", False)) is not bool:
            raise AlgorithmConfigurationError("kv_cache must be boolean")
        seed = config.get("random_state", 42)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise AlgorithmConfigurationError(
                "random_state must be an unsigned 32-bit integer"
            )
        if not config.get("output"):
            raise AlgorithmConfigurationError("output.bundle_uri is required")
        if config.get("task", "classification") not in ("classification", "regression"):
            raise AlgorithmConfigurationError("Invalid TabICL task")
        # Derive the resource limits here so the shared adapter needs no knowledge
        # of context size, caching or the estimator's accepted column types.
        budget = {
            "max_input_rows_per_worker": config["max_context_rows"],
            "max_batch_bytes": 1024**2,
            "max_worker_materialization_bytes": 16 * 1024**2,
        }
        if config.get("materialization_budget", budget) != budget:
            raise AlgorithmConfigurationError(
                "TabICL materialization limits are derived from max_context_rows"
            )
        config["materialization_budget"] = budget
        return config


class TabICLInputValidator(TabularInputValidator):
    schema_digest = "7" * 64

    def validate(self, value: Mapping[str, Any]) -> Mapping[str, Any]:
        super().validate(value)
        bindings = value["bindings"]
        if len(bindings) != 1 or bindings[0].get("sample_weight_name"):
            raise AlgorithmConfigurationError(
                "TabICL expects one unweighted train context"
            )
        if len(bindings[0]["feature_names"]) > MAX_FEATURES:
            raise AlgorithmConfigurationError(
                f"Reduce TabICL context to at most {MAX_FEATURES} features"
            )
        return value


def _binding(name: str, digit: str, validator: str) -> ContractBinding:
    return ContractBinding(
        contract_id=name,
        schema_version=1,
        schema_digest=digit * 64,
        validator_ref=QualifiedReference.parse(
            f"tributo.algorithms.builtin.classical.contracts:{validator}"
        ),
    )


TABICL_DESCRIPTOR = AlgorithmBuilder.from_joblib_estimator_recipe(
    spec=AlgorithmSpec(
        name="tabicl",
        trainer_cls=None,
        version="1.0.0",
        default_config={},
        supported_tasks=("fit",),
        operations=("fit",),
        problem_types=(
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTI_CLASS_CLASSIFICATION,
            ProblemType.REGRESSION,
        ),
        capabilities=(Capability.EXPORTABLE,),
        learning_paradigm="supervised",
        model_family="tabular_foundation",
        data_modalities=("tabular",),
        lifecycle_kind="batch_fit",
        allowed_execution_modes=(ExecutionMode.JOBLIB_ESTIMATOR.value,),
        config_contract_ref=_CONFIG,
        input_contract_ref="tributo.official.tabicl.input.v1",
        output_contract_ref=_OUTPUT,
    ),
    implementation_id="tributo.official.tabicl.joblib",
    implementation_version="1.0.0",
    recipe=f"{_MODULE}.recipe:TabICLRecipe",
    environment=EnvironmentSpec(
        environment_id="tributo.official.tabicl.v1",
        dependencies=(
            "tabicl==2.2.1",
            "numpy>=2,<3",
            "scikit-learn>=1.4,<2",
            "torch>=2.2",
            f"tributo=={__version__}",
        ),
    ),
    allowed_config_keys=None,
    supported_worker_range=WorkerRange(1, 1),
    supported_execution_profiles=(ExecutionProfile.LOCAL, ExecutionProfile.CLUSTER),
    resources_per_worker=WorkerResources(num_cpus=1),
    package_name="tributo",
    package_version=__version__,
    tributo_version_spec=">=2.5.0.dev0",
    policy=JoblibEstimatorPolicy(max_materialized_rows=MAX_ROWS),
    exporter=f"{_MODULE}.bundle:export_tabicl",
    flavor_id="tabicl-native-v1",
    contract_bindings=ContractBindingSet(
        config=ContractBinding(
            contract_id=_CONFIG,
            schema_version=1,
            schema_digest=TabICLConfigValidator.schema_digest,
            validator_ref=QualifiedReference.parse(
                f"{_MODULE}.descriptor:TabICLConfigValidator"
            ),
        ),
        input=ContractBinding(
            contract_id="tributo.official.tabicl.input.v1",
            schema_version=1,
            schema_digest=TabICLInputValidator.schema_digest,
            validator_ref=QualifiedReference.parse(
                f"{_MODULE}.descriptor:TabICLInputValidator"
            ),
        ),
        output=_binding(_OUTPUT, "3", "SklearnOutputValidator"),
        coverage=_binding(
            "tributo.official.distributed.coverage.v1",
            "4",
            "DistributedCoverageValidator",
        ),
    ),
    is_default=True,
)
