"""Project dataset roles onto the existing algorithm input contracts."""

from typing import Any

from tributo.algorithms.api import InputBinding, InputBindingSet
from tributo.algorithms.core.contracts import validate_contract_value
from tributo.config import AlgorithmInputConfig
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


def validate_training_inputs(
    algorithm: str, bindings: list[InputBinding], config: dict[str, Any]
) -> dict[str, Any]:
    registration = catalog.default_fit(algorithm)
    spec = catalog.training_spec(registration) if registration else None
    if registration is None or spec is None:
        raise PlatformError(
            "The selected algorithm cannot train on this platform.", 422
        )
    names = {item.name for item in bindings}
    allowed = {role.name for role in spec.roles}
    required = {role.name for role in spec.roles if role.required} | {"train"}
    if not required <= names <= allowed:
        raise PlatformError("The input roles do not match the selected algorithm.", 422)
    try:
        inputs = InputBindingSet(bindings=tuple(bindings))
        payload = inputs.descriptor_payload()
        if registration.contract_bindings is not None:
            # Only mapping metadata is available before the worker resolves the sources.
            validate_contract_value(
                registration.contract_bindings.input,
                {
                    **payload,
                    "descriptors": {
                        item.name: item.descriptor_payload() for item in bindings
                    },
                },
            )
    except (ValueError, TributoError):
        raise PlatformError(
            "Training requires valid role, feature order, and label mappings.", 422
        ) from None

    if not config:
        return payload
    if not catalog.validate(registration, config).valid:
        raise PlatformError("The SDK rejected the algorithm configuration.", 422)
    train = inputs.primary
    features = list(train.feature_names)
    data = config.get("data", {})
    if spec.column_mapping == "data":
        if (
            data.get("label_col") != train.label_name
            or data.get("feature_columns", features) != features
        ):
            raise PlatformError(
                "Mapped columns must match data.label_col and data.feature_columns.",
                422,
            )
    elif spec.column_mapping == "treatment":
        columns = data.get("feature_columns")
        if (
            not isinstance(columns, list)
            or not all(isinstance(column, str) for column in columns)
            or not isinstance(data["identity_col"], str)
            or not isinstance(data["treatment_col"], str)
            or set(features) != {*columns, data["identity_col"], data["treatment_col"]}
            or train.label_name != data["outcome_col"]
        ):
            raise PlatformError(
                "Mapped columns must match the X-Learner configuration.", 422
            )
    elif spec.column_mapping == "feature_count":
        expected = config.get(
            "feature_count", len(features) if algorithm == "kmeans" else 2
        )
        if expected != len(features):
            raise PlatformError("feature_count must match the training features.", 422)
    elif spec.column_mapping == "input_features":
        model = config.get("model", {})
        if not isinstance(model, dict) or model.get("input_features", 4) != len(
            features
        ):
            raise PlatformError(
                "model.input_features must match the training features.", 422
            )
    if (
        algorithm == "xgboost"
        and config.get("training", {}).get("early_stopping_rounds") is not None
        and "validation" not in names
    ):
        raise PlatformError("XGBoost early stopping requires a validation dataset.")
    return payload


def validate_sdk_inputs(
    algorithm: str, inputs: dict[str, AlgorithmInputConfig], config: dict[str, Any]
) -> None:
    try:
        bindings = [
            InputBinding(
                name=role,
                resolver_id="tributo.platform.sdk",
                reference=role,
                feature_names=tuple(item.features),
                label_name=item.label,
                sample_weight_name=item.sample_weight,
            )
            for role, item in inputs.items()
        ]
    except (ValueError, TributoError):
        raise PlatformError("Invalid SDK training inputs.", 422) from None
    validate_training_inputs(algorithm, bindings, config)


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
        elif request.workflow != "prediction":
            if mapping.identity or mapping.treatment:
                raise PlatformError("Unexpected identity or treatment mapping.", 422)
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
    return validate_training_inputs(request.workflow, validated, request.configuration)
