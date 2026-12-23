"""Project dataset roles onto the existing algorithm input contracts."""

from typing import Any

from tributo.algorithms.api import InputBinding, InputBindingSet
from tributo.algorithms.builtin.xgboost.contracts import XGBoostInputValidator
from tributo.exceptions import TributoError

from . import catalog
from .tributo_platform_worker.contracts import (
    BindingInput,
    DatasetRevision,
    PlatformError,
)

# Only source types mapped to Arrow integer, float, or boolean by the
# native readers. Wider integers and fixed precision decimals need an
# explicit conversion before they can be used as model features.
_NUMERIC_TYPES = frozenset(
    {
        "boolean",
        "bool",
        "tinyint",
        "smallint",
        "int",
        "integer",
        "bigint",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float",
        "float32",
        "float64",
        "double",
    }
)


def _numeric(type_name: str) -> bool:
    name = type_name.strip().lower()
    for wrapper in ("lowcardinality(", "nullable("):
        if name.startswith(wrapper) and name.endswith(")"):
            name = name[len(wrapper) : -1].strip()
    base = name.split("(", 1)[0].strip()
    return base in _NUMERIC_TYPES


def validate_binding(
    request: BindingInput, datasets: dict[str, DatasetRevision]
) -> dict[str, Any]:
    if request.workflow == "prediction":
        if set(request.roles) != {"test"} or request.roles["test"].identity is None:
            raise PlatformError(
                "Prediction requires an independent test dataset and row ID."
            )
    elif request.workflow == "x_learner" and set(request.roles) != {"train"}:
        raise PlatformError("X-Learner requires exactly one train dataset.")

    validated = []
    for role, mapping in request.roles.items():
        types = {column.name: column.type for column in datasets[role].schema_columns}
        all_columns = (
            *mapping.features,
            mapping.label,
            mapping.identity,
            mapping.treatment,
        )
        chosen = [column for column in all_columns if column is not None]
        if len(set(chosen)) != len(chosen):
            raise PlatformError(f"{role} mappings must use distinct columns.")
        for column in chosen:
            if column not in types:
                raise PlatformError(f"{role} column {column} is not in the revision.")
        projected = mapping.features
        if request.workflow == "x_learner":
            if not mapping.label or not mapping.identity or not mapping.treatment:
                raise PlatformError(
                    "X-Learner requires outcome, row ID, and treatment columns."
                )
            projected = (*mapping.features, mapping.identity, mapping.treatment)
            numeric = (*mapping.features, mapping.treatment, mapping.label)
        elif request.workflow == "xgboost":
            numeric = (*mapping.features, *((mapping.label,) if mapping.label else ()))
        else:
            if mapping.label or mapping.treatment:
                raise PlatformError("Prediction maps model inputs and a row ID.")
            numeric = ()
        for column in numeric:
            if not _numeric(types[column]):
                raise PlatformError(f"{role} column {column} must be numeric.")
        try:
            validated.append(
                InputBinding(
                    name=role,
                    resolver_id="tributo.platform.dataset",
                    reference=str(mapping.revision),
                    feature_names=projected,
                    label_name=mapping.label,
                )
            )
        except (ValueError, TributoError):
            raise PlatformError(f"The SDK rejected the {role} input mapping.") from None

    if request.workflow == "prediction":
        return {"primary_role": "test", "bindings": [validated[0].descriptor_payload()]}
    try:
        binding = InputBindingSet(bindings=tuple(validated)).descriptor_payload()
        if request.workflow == "xgboost":
            XGBoostInputValidator().validate(binding)
    except (ValueError, TributoError):
        raise PlatformError(
            "Training requires valid role, feature order, and label mappings."
        ) from None

    registration = catalog.default_fit(request.workflow)
    if registration is None:
        raise PlatformError("The algorithm is unavailable in this SDK.")
    config = request.configuration
    if config:
        result = catalog.validate(registration, config)
        if not result.valid:
            raise PlatformError("The SDK rejected the algorithm configuration.")
        train = request.roles["train"]
        data = config.get("data", {})
        expected: dict[str, Any] = {"feature_columns": list(train.features)}
        if request.workflow == "xgboost":
            expected["label_col"] = train.label
        else:
            expected.update(
                identity_col=train.identity,
                treatment_col=train.treatment,
                outcome_col=train.label,
            )
        for field, value in expected.items():
            if field in data and data[field] != value:
                raise PlatformError(f"Mapped columns must match data.{field}.")
        if (
            request.workflow == "xgboost"
            and config.get("training", {}).get("early_stopping_rounds") is not None
            and "validation" not in request.roles
        ):
            raise PlatformError("XGBoost early stopping requires a validation dataset.")
    return binding
