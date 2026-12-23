"""Project the SDK catalog and validate the selected FIT configuration."""

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ValidationError

from tributo.algorithms.api import (
    AlgorithmOperation,
    AlgorithmRegistration,
    AlgorithmResolutionError,
    FrameworkNativeInputRoute,
    FrameworkNativePolicy,
    TorchDatasetRoute,
    TorchPolicy,
)
from tributo.algorithms.core.contracts import resolve_algorithm_config
from tributo.exceptions import TributoError
from tributo.training.catalog import AlgorithmCatalogRecord
from tributo.training.registry import get_execution_registry

from .xgboost import XGBOOST_FORM, XGBOOST_IMPLEMENTATION, XGBOOST_ISSUES


class AlgorithmSummary(BaseModel):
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


class InputRole(BaseModel):
    name: str
    required: bool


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


def summarize(record: AlgorithmCatalogRecord) -> AlgorithmSummary:
    spec = record.spec
    return AlgorithmSummary(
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


def describe(record: AlgorithmCatalogRecord) -> AlgorithmDetail:
    registration = default_fit(record.name)
    implementation = None
    roles = None
    schema = None
    example: dict[str, Any] = {}
    if registration is not None:
        implementation = registration.implementation.implementation_id
        policy = (
            registration.distribution_spec.policy
            if registration.distribution_spec
            else None
        )
        routes: tuple[FrameworkNativeInputRoute | TorchDatasetRoute, ...] = ()
        if isinstance(policy, FrameworkNativePolicy):
            routes = policy.input_routes
        elif isinstance(policy, TorchPolicy):
            routes = policy.dataset_routing
        roles = [
            InputRole(name=route.role, required=route.required) for route in routes
        ] or None
        if implementation == XGBOOST_IMPLEMENTATION:
            schema = XGBOOST_FORM
            example = schema["examples"][0]
    return AlgorithmDetail(
        **summarize(record).model_dump(),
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
