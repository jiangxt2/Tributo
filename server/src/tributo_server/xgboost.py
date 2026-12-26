"""Form metadata for the official XGBoost FIT configuration."""

from typing import Any

XGBOOST_IMPLEMENTATION = "tributo.official.boosting.xgboost"

XGBOOST_FORM: dict[str, Any] = {
    "type": "object",
    "properties": {
        "data": {
            "type": "object",
            "title": "Data",
            "properties": {"label_col": {"type": "string", "title": "Label column"}},
        },
        "model": {
            "type": "object",
            "title": "Model",
            "properties": {
                "objective": {
                    "type": "string",
                    "title": "Objective",
                    "suggestions": [
                        "binary:logistic",
                        "multi:softprob",
                        "reg:squarederror",
                    ],
                },
                "eval_metric": {
                    "type": "string",
                    "title": "Evaluation metric",
                    "suggestions": ["logloss", "mlogloss", "auc", "rmse", "mae"],
                },
                "max_depth": {"type": "integer", "title": "Max depth", "minimum": 0},
                "learning_rate": {
                    "type": "number",
                    "title": "Learning rate",
                    "minimum": 0,
                    "maximum": 1,
                },
                "subsample": {
                    "type": "number",
                    "title": "Subsample",
                    "minimum": 0,
                    "maximum": 1,
                },
            },
        },
        "training": {
            "type": "object",
            "title": "Training",
            "properties": {
                "num_rounds": {
                    "type": "integer",
                    "title": "Boosting rounds",
                    "minimum": 1,
                },
            },
        },
        "output": {
            "type": "object",
            "title": "Output",
            "properties": {
                "bundle_uri": {"type": "string", "title": "Bundle location"}
            },
        },
        "ray": {
            "type": "object",
            "title": "Ray Train storage",
            "properties": {
                "storage_path": {"type": "string", "title": "Checkpoint path"}
            },
        },
    },
    "examples": [
        {
            "data": {"label_col": "label"},
            "model": {
                "objective": "binary:logistic",
                "max_depth": 6,
                "learning_rate": 0.3,
                "subsample": 1.0,
            },
            "training": {"num_rounds": 10},
            "output": {"bundle_uri": "/tmp/tributo-studio-example/bundle"},
            "ray": {"storage_path": "/tmp/tributo-studio-example/ray"},
        }
    ],
}

# The SDK currently exposes these errors as messages without structured paths.
# A changed message falls back to a configuration-level error.
XGBOOST_ISSUES: dict[str, tuple[list[str | int], str]] = {
    "data.label_col is required": (["data", "label_col"], "Enter a label column."),
    "output.bundle_uri is required": (
        ["output", "bundle_uri"],
        "Enter an example Bundle URI in JSON.",
    ),
    "ray.storage_path is required": (
        ["ray", "storage_path"],
        "Enter an example Ray storage path in JSON.",
    ),
    "XGBoost num_rounds/num_boost_round must be positive": (
        ["training", "num_rounds"],
        "Enter a positive integer for boosting rounds.",
    ),
}
