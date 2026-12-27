"""Studio editing hints for the built-in SDK configuration contracts."""

from typing import Any

from .xgboost import XGBOOST_FORM


def group(title: str, **fields: Any) -> dict[str, Any]:
    return {"type": "object", "title": title, "properties": fields}


def number(
    title: str,
    minimum: float = 0,
    *,
    integer: bool = False,
    maximum: float | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "title": title,
        "type": "integer" if integer else "number",
        "minimum": minimum,
    }
    if maximum is not None:
        result["maximum"] = maximum
    return result


def text(title: str, *choices: str) -> dict[str, Any]:
    return {"title": title, "type": "string", "choices": choices}


def algorithm_form(name: str) -> dict[str, Any] | None:
    if name == "xgboost":
        return XGBOOST_FORM
    fields: dict[str, Any] = {}
    if name == "lightgbm":
        fields["data"] = group(
            "Data",
            label_col=text("Label column"),
            feature_columns={"title": "Ordered features", "type": "strings"},
        )
        fields["model"] = group(
            "Model",
            objective=text(
                "Objective",
                "binary",
                "regression",
                "multiclass",
                "multiclassova",
                "multiclassova2",
            ),
            num_class=number("Classes", 2, integer=True),
            num_leaves=number("Leaves", 2, integer=True),
            learning_rate=number("Learning rate"),
        )
        fields["training"] = group(
            "Training",
            num_rounds=number("Boosting rounds", 1, integer=True, maximum=10000),
        )
    elif name == "random_forest":
        fields.update(
            task=text("Task", "classification", "regression"),
            n_estimators=number("Trees", 1, integer=True),
            max_depth=number("Max depth", 1, integer=True),
            max_features=text("Max features", "sqrt", "log2"),
            seed=number("Seed", integer=True),
        )
    elif name in ("linear_regression", "logistic_regression", "kmeans"):
        fields.update(
            feature_count=number("Feature count", 1, integer=True),
            tolerance=number("Tolerance"),
        )
        if name == "kmeans":
            fields.update(
                n_clusters=number("Clusters", 1, integer=True),
                max_iter=number("Max iterations", 1, integer=True),
                seed=number("Seed", integer=True),
            )
        else:
            fields["learning_rate"] = number("Learning rate")
            if name == "logistic_regression":
                fields["C"] = number("Inverse regularization strength")
    elif name in ("dnn", "pu"):
        fields["model"] = group(
            "Model",
            input_features=number("Feature count", 1, integer=True),
            hidden_units={"title": "Hidden units", "type": "integers"},
        )
        fields["optimizer"] = group("Optimizer", learning_rate=number("Learning rate"))
        fields["training"] = group(
            "Training",
            epochs=number("Epochs", 1, integer=True),
            batch_size=number("Batch size", 1, integer=True),
        )
        if name == "pu":
            fields["loss"] = group(
                "Loss",
                type=text("Risk estimator", "nnpu", "upu"),
                class_prior=number("Positive class prior", maximum=1),
            )
    elif name == "x_learner":
        fields["data"] = group(
            "Data",
            feature_columns={"title": "Ordered features", "type": "strings"},
            identity_col=text("Row ID"),
            treatment_col=text("Treatment"),
            outcome_col=text("Outcome"),
        )
        fields["training"] = group(
            "Training",
            cross_fit_folds=number("Cross-fitting folds", 2, integer=True, maximum=20),
            num_rounds=number("Boosting rounds", 1, integer=True),
            propensity_clip={"title": "Propensity bounds", "type": "numbers"},
        )
    else:
        return None
    fields["output"] = group("Output", bundle_uri=text("Bundle location"))
    if name in ("lightgbm", "x_learner", "dnn", "pu"):
        fields["ray"] = group("Ray Train storage", storage_path=text("Checkpoint path"))
    return group("Algorithm configuration", **fields)
