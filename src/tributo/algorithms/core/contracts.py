"""Runtime resolution for lightweight algorithm contract validators."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from tributo._common.immutable import deep_thaw
from tributo.algorithms.api import (
    AlgorithmConfigurationError,
    ContractBinding,
    canonical_digest,
)
from tributo.algorithms.api.models import AlgorithmRegistration
from tributo.algorithms.spi.contracts import AlgorithmContractValidator
from tributo.util.annotations import DeveloperAPI


def _load_validator(binding: ContractBinding) -> AlgorithmContractValidator:
    reference = binding.validator_ref
    try:
        value: object = importlib.import_module(reference.module)
        for segment in reference.qualname.split("."):
            value = getattr(value, segment)
        validator = value() if isinstance(value, type) else value
    except Exception as exc:
        raise AlgorithmConfigurationError(
            f"cannot load contract validator for {binding.contract_id!r}"
        ) from exc
    if not isinstance(validator, AlgorithmContractValidator):
        raise AlgorithmConfigurationError(
            f"contract validator for {binding.contract_id!r} does not implement "
            "AlgorithmContractValidator"
        )
    if validator.api_version != 1:
        raise AlgorithmConfigurationError(
            f"unsupported contract validator api_version for {binding.contract_id!r}"
        )
    if validator.schema_digest != binding.schema_digest:
        raise AlgorithmConfigurationError(
            f"contract validator schema digest mismatch for {binding.contract_id!r}"
        )
    return validator


@DeveloperAPI
def validate_contract_binding(binding: ContractBinding) -> None:
    """Load one selected lightweight Validator and verify its bound schema."""
    _load_validator(binding)


@DeveloperAPI
def validate_contract_value(
    binding: ContractBinding,
    value: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and canonicalize one contract value after algorithm selection."""
    try:
        validated = _load_validator(binding).validate(value)
    except AlgorithmConfigurationError:
        raise
    except Exception as exc:
        raise AlgorithmConfigurationError(
            f"contract validation failed for {binding.contract_id!r}"
        ) from exc
    if not isinstance(validated, Mapping):
        raise AlgorithmConfigurationError(
            f"contract validator for {binding.contract_id!r} must return a mapping"
        )
    normalized = dict(deep_thaw(validated))
    canonical_digest(normalized)
    return normalized


def resolve_algorithm_config(
    registration: AlgorithmRegistration, user_config: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge top-level defaults and apply the selected configuration contract."""
    config = dict(deep_thaw(registration.spec.default_config))
    config.update(deep_thaw(user_config))
    allowed = registration.implementation.allowed_config_keys
    if allowed is not None and (unknown := sorted(set(config) - set(allowed))):
        raise AlgorithmConfigurationError(
            f"configuration contains undeclared key(s): {unknown}"
        )
    if registration.contract_bindings is not None:
        config = validate_contract_value(registration.contract_bindings.config, config)
        if allowed is not None and (unknown := sorted(set(config) - set(allowed))):
            raise AlgorithmConfigurationError(
                f"validated configuration contains undeclared key(s): {unknown}"
            )
    return config


__all__ = [
    "resolve_algorithm_config",
    "validate_contract_binding",
    "validate_contract_value",
]
