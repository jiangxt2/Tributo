"""Project the SDK catalog and validate the selected FIT configuration."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from tributo.algorithms import validate_worker_environment
from tributo.algorithms.api import (
    AlgorithmDependencyError,
    AlgorithmOperation,
    AlgorithmRegistration,
    AlgorithmResolutionError,
    EnvironmentSpec,
    ExecutionProfile,
    FrameworkNativeInputRoute,
    FrameworkNativePolicy,
    IterativeOptimizationPolicy,
    ResultPolicy,
    TorchDatasetRoute,
    TorchPolicy,
)
from tributo.algorithms.core.contracts import resolve_algorithm_config
from tributo.exceptions import TributoError
from tributo.training.catalog import AlgorithmCatalogRecord
from tributo.training.registry import get_execution_registry

from .forms import algorithm_form
from .xgboost import XGBOOST_FORM, XGBOOST_IMPLEMENTATION, XGBOOST_ISSUES


class InputRole(BaseModel):
    name: str
    required: bool


class TrainingSpec(BaseModel):
    roles: list[InputRole]
    labeled: bool
    column_mapping: (
        Literal["data", "treatment", "feature_count", "input_features"] | None
    )
    requires_storage: bool
    min_workers: int
    max_workers: int
    min_cpus: float


class AlgorithmSummary(BaseModel):
    missing_dependencies: list[str] | None = None
    training: TrainingSpec | None
    execution_profiles: tuple[str, ...]
    name: str
    registered: bool
    implementations: tuple[str, ...]
    input_views: tuple[str, ...]
    problem_types: tuple[str, ...]
    model_family: str | None
    capabilities: tuple[str, ...]
    stability: str
    supported: bool
    validated_profiles: tuple[str, ...]
    limitations: tuple[str, ...]


class AlgorithmDetail(AlgorithmSummary):
    fit_implementation: str | None
    input_roles: list[InputRole] | None
    can_validate: bool
    form_schema: dict[str, Any] | None
    example: dict[str, Any]


class ConfigIssue(BaseModel):
    path: list[str | int]
    message: str


class ConfigValidation(BaseModel):
    valid: bool
    issues: list[ConfigIssue]


def _missing_dependencies(environment: EnvironmentSpec) -> list[str]:
    """Check installed distributions locally without importing or installing algorithms."""
    try:
        validate_worker_environment(environment)
        return []
    except AlgorithmDependencyError:
        pass
    missing = []
    groups = [(dep,) for dep in environment.dependencies]
    for group in [*groups, *environment.dependency_alternatives]:
        try:
            candidate = replace(
                environment,
                dependencies=group if len(group) == 1 else (),
                dependency_alternatives=(group,) if len(group) > 1 else (),
            )
            validate_worker_environment(candidate)
        except AlgorithmDependencyError:
            missing.append(" / ".join(group))
    return missing or [f"Python {environment.python}"]


def summarize(
    record: AlgorithmCatalogRecord, *, local: bool = False
) -> AlgorithmSummary:
    spec = record.spec
    registration = default_fit(record.name) if record.available else None
    return AlgorithmSummary(
        training=training_spec(registration) if registration else None,
        missing_dependencies=_missing_dependencies(registration.environment)
        if local and registration
        else None,
        execution_profiles=record.execution_profiles,
        name=record.name,
        registered=record.available,
        implementations=record.implementation_ids,
        input_views=record.input_views,
        problem_types=tuple(t.value for t in spec.problem_types) if spec else (),
        model_family=spec.model_family if spec else None,
        capabilities=tuple(c.value for c in spec.capabilities) if spec else (),
        stability=record.stability,
        supported=record.supported,
        validated_profiles=record.validated_execution_profiles,
        limitations=record.limitations,
    )


def default_fit(name: str) -> AlgorithmRegistration | None:
    try:
        return get_execution_registry().resolve(
            algorithm=name, operation=AlgorithmOperation.FIT, implementation_id=None
        )
    except AlgorithmResolutionError:
        return None


def input_roles(registration: AlgorithmRegistration) -> list[InputRole]:
    distribution = registration.distribution_spec
    policy = distribution.policy if distribution else None
    routes: tuple[FrameworkNativeInputRoute | TorchDatasetRoute, ...] = ()
    if isinstance(policy, FrameworkNativePolicy):
        routes = policy.input_routes
    elif isinstance(policy, TorchPolicy):
        routes = policy.dataset_routing
    return [
        InputRole(name=route.role, required=route.required) for route in routes
    ] or [InputRole(name="train", required=True)]


def training_spec(registration: AlgorithmRegistration) -> TrainingSpec | None:
    """Project default FIT capabilities onto Studio's CPU Ray Jobs workflow."""
    spec = registration.spec
    distribution = registration.distribution_spec
    if (
        distribution is None
        or ExecutionProfile.CLUSTER not in distribution.supported_execution_profiles
        or distribution.result_policy != ResultPolicy.BUNDLE_REQUIRED
        or "ray_data"
        not in registration.implementation.input_compatibility.accepted_input_views
        or spec.name == "prediction"
    ):
        return None
    resources = distribution.resources_per_worker
    workers = distribution.supported_worker_range
    if (
        resources.num_gpus
        or resources.custom
        or resources.memory_bytes
        or workers.minimum > 1024
        or resources.num_cpus > 1024
    ):
        return None
    roles = input_roles(registration)
    if not any(role.name == "train" for role in roles):
        return None
    mapping = None
    if spec.input_contract_ref == "tributo.causal.binary_tabular.v1":
        mapping = "treatment"
    elif spec.input_contract_ref == "tributo.algorithm-input.ray-tabular.v1":
        mapping = "data"
    elif spec.name in ("linear_regression", "logistic_regression", "kmeans"):
        mapping = "feature_count"
    elif spec.name in ("dnn", "pu"):
        mapping = "input_features"
    return TrainingSpec(
        roles=roles,
        labeled=spec.learning_paradigm != "unsupervised",
        column_mapping=mapping,
        requires_storage=mapping in ("data", "treatment"),
        min_workers=workers.minimum,
        max_workers=min(workers.maximum or 1024, 1024),
        min_cpus=max(resources.num_cpus, 0.1),
    )


def training_example(registration: AlgorithmRegistration) -> dict[str, Any]:
    from tributo._common.immutable import deep_thaw

    name = registration.spec.name
    base = f"/tmp/tributo-studio-example/{name}"
    config = dict(deep_thaw(registration.spec.default_config))
    config["output"] = {"bundle_uri": f"{base}/bundle"}
    distribution = registration.distribution_spec
    limit_key = registration.spec.iteration_limit_config_key
    if (
        limit_key is not None
        and distribution is not None
        and isinstance(distribution.policy, IterativeOptimizationPolicy)
    ):
        config[limit_key] = distribution.policy.max_rounds
    if name in ("lightgbm", "x_learner"):
        config.update(ray={"storage_path": f"{base}/ray"}, training={"num_rounds": 10})
    if name == "lightgbm":
        config.update(
            data={"label_col": "label"},
            model={"objective": "binary", "num_leaves": 31, "learning_rate": 0.1},
        )
    elif name == "x_learner":
        config.update(
            data={
                "feature_columns": ["signal", "secondary"],
                "identity_col": "row_id",
                "treatment_col": "treatment",
                "outcome_col": "label",
            },
            model={"outcome": {}, "effect": {}, "propensity": {}},
            training={
                "cross_fit_folds": 5,
                "num_rounds": 10,
                "propensity_clip": [0.01, 0.99],
            },
        )
    elif name in ("dnn", "pu"):
        config["model"] = {"input_features": 2, "hidden_units": [16, 8]}
        config["training"] = {"epochs": 1, "batch_size": 32}
        config["optimizer"] = {"learning_rate": 0.001}
        if name == "pu":
            config["loss"] = {"type": "nnpu", "class_prior": 0.5}
    elif name in ("linear_regression", "logistic_regression"):
        config.update(
            feature_count=2,
            learning_rate=0.05 if name == "linear_regression" else 0.25,
            tolerance=1e-6,
        )
        if name == "logistic_regression":
            config["C"] = 1.0
    elif name == "kmeans":
        config.update(tolerance=1e-4, seed=0)
    elif name == "random_forest":
        config.update(
            n_estimators=32, task="classification", max_features="sqrt", seed=42
        )
    return config


def describe(record: AlgorithmCatalogRecord, *, local: bool = False) -> AlgorithmDetail:
    registration = default_fit(record.name)
    implementation = None
    roles = None
    schema = None
    example: dict[str, Any] = {}
    if registration is not None:
        implementation = registration.implementation.implementation_id
        roles = input_roles(registration)
        if implementation == XGBOOST_IMPLEMENTATION:
            schema = XGBOOST_FORM
            example = schema["examples"][0]
        elif record.available and training_spec(registration):
            schema = algorithm_form(record.name)
            example = training_example(registration)
    return AlgorithmDetail(
        **summarize(record, local=local).model_dump(),
        fit_implementation=implementation,
        input_roles=roles,
        can_validate=registration is not None
        and registration.contract_bindings is not None,
        form_schema=schema,
        example=example,
    )


def validate(
    registration: AlgorithmRegistration, config: Mapping[str, Any]
) -> ConfigValidation:
    try:
        resolve_algorithm_config(registration, config)
    except (ValueError, TributoError) as error:
        validation_error = error.__cause__ or error
        if isinstance(validation_error, ValidationError):
            issues = [
                ConfigIssue(path=list(issue["loc"]), message="Invalid parameter value.")
                for issue in validation_error.errors(include_input=False)
            ]
        else:
            known_issue = (
                XGBOOST_ISSUES.get(str(validation_error))
                if registration.implementation.implementation_id
                == XGBOOST_IMPLEMENTATION
                else None
            )
            path, message = known_issue or ([], "The SDK rejected this configuration.")
            issues = [ConfigIssue(path=path, message=message)]
        return ConfigValidation(valid=False, issues=issues)
    return ConfigValidation(valid=True, issues=[])
