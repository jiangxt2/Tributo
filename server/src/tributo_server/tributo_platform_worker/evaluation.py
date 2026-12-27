"""Bounded evaluation of completed prediction fragments. No model execution."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from tributo.algorithms.builtin._evaluation import (
    BinaryClassificationEvaluator,
    RegressionEvaluator,
)

_LIMIT = 100_000


def _points(x, y, n=160):
    indices = np.linspace(0, len(x) - 1, min(n, len(x)), dtype=int)
    return np.column_stack((x[indices], y[indices])).tolist()


def binary(y, score):
    if not np.isin(y, [0, 1]).all():
        return {}
    pos = y == 1
    evaluator = BinaryClassificationEvaluator([0.5])
    evaluator.update(y, score)
    report = evaluator.report()["thresholds"][0]
    metrics = {
        key: report[key.lower()]
        for key in ("Accuracy", "Precision", "Recall", "F1")
        if report[key.lower()] is not None
    }
    confusion = [n for row in report["confusion_matrix"] for n in row]
    result = {"metrics": metrics, "confusion": confusion}
    # Use the complete score vector, never interpolate the sampled ROC plot.
    uppers = np.arange(101) / 100
    positive = np.sort(score[pos])
    negative = np.sort(score[~pos])
    fn = np.searchsorted(positive, uppers, side="left")
    tn = np.searchsorted(negative, uppers, side="left")
    result["threshold_counts"] = np.column_stack(
        (tn, len(negative) - tn, fn, len(positive) - fn)
    ).tolist()
    if pos.any() and not pos.all():
        order = np.argsort(-score, kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]
        tpr = np.r_[0, pos[order].cumsum()[ends] / pos.sum()]
        fpr = np.r_[0, (~pos[order]).cumsum()[ends] / (~pos).sum()]
        metrics["KS"] = float(np.max(np.abs(tpr - fpr)))
        coverage = (ends + 1) / len(y)
        result["lift"] = _points(coverage, tpr[1:] / coverage)
        metrics["AUC"] = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
        result["roc"] = _points(fpr, tpr)
        # Group tied scores at the same threshold, as for ROC.
        precision = np.cumsum(pos[order])[ends] / (ends + 1)
        result["pr"] = _points(tpr, np.r_[1.0, precision])
        metrics["Average precision"] = float(np.sum(np.diff(tpr) * precision))
    return result


def regression(y, score):
    errors = y - score
    evaluator = RegressionEvaluator()
    evaluator.update(y, score)
    report = evaluator.report()
    metrics = {"RMSE": report["rmse"], "MAE": report["mae"]}
    if report["r2"] is not None:
        metrics["R²"] = report["r2"]
    # Positive residuals indicate under-prediction.
    return {
        "metrics": metrics,
        "scatter": _points(y, score),
        "residuals": _histogram(errors),
    }


def uplift(y, score, treatment):
    # Empirical cumulative treatment-control response difference, tied scores grouped.
    if not np.isin(treatment, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        return {}
    order = np.argsort(-score, kind="stable")
    t = treatment[order]
    ends = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]
    nt = t.cumsum()[ends]
    nc = ends + 1 - nt
    valid = (nt > 0) & (nc > 0)
    if not valid.any():
        return {}
    treated = (y[order] * t).cumsum()[ends][valid] / nt[valid]
    control = (y[order] * (1 - t)).cumsum()[ends][valid] / nc[valid]
    coverage = np.r_[0, (ends[valid] + 1) / len(y)]
    gain = np.r_[0, treated - control] * coverage
    area = float(np.sum(np.diff(coverage) * (gain[1:] + gain[:-1]) / 2))
    return {
        "metrics": {
            "AUUC": area,
            "Qini": float(area - gain[-1] / 2),
            "Mean CATE": float(score.mean()),
        },
        "uplift": _points(coverage, gain),
    }


def cohorts(values):
    """Keep tied CATEs together and show achieved group sizes."""
    boundaries = np.unique(np.quantile(values, [0.2, 0.4, 0.6, 0.8]))
    group = np.searchsorted(boundaries, values, side="left")
    return [
        {
            "count": int(len(rows)),
            "mean": float(rows.mean()),
            "low": float(rows.min()),
            "high": float(rows.max()),
        }
        for i in np.unique(group)
        if len(rows := values[group == i])
    ]


def _truth(path: Path, ids):
    table = pq.read_table(path)
    keys = table["row_id"].to_numpy()
    if len(keys) != len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Inconsistent evaluation row IDs")
    order = keys.argsort()
    if not np.array_equal(keys[order], np.sort(ids)):
        raise ValueError("Unmatched evaluation row IDs")
    return table.take(order[np.searchsorted(keys[order], ids)])


def _histogram(values):
    counts, edges = np.histogram(values, bins=16)
    return {"counts": counts.tolist(), "edges": edges.tolist()}


def _legacy_task(algorithm: str | None, tensor: str) -> str | None:
    """Use known output contracts for models registered before task metadata."""
    if (
        algorithm == "linear_regression"
        or (algorithm == "xgboost" and tensor == "prediction")
        or (algorithm in ("lightgbm", "random_forest") and tensor == "variable")
    ):
        return "regression"
    if algorithm in ("logistic_regression", "dnn", "pu") or (
        algorithm in ("xgboost", "lightgbm", "random_forest")
        and tensor in ("probabilities", "probability")
    ):
        return "classification"
    return None


def summarize(execution, manifest, seconds):
    result = {"seconds": seconds, "throughput": manifest.rows / max(seconds, 1e-6)}
    if not manifest.rows:
        return result
    outputs = {
        item.tensor_name: item.column
        for item in execution.request.output_binding.tensors
    }
    algorithm = execution.algorithm
    choice = next(
        (
            k
            for k in (
                "cate",
                "probabilities",
                "probability",
                "variable",
                "output",
                "score",
                "label",
            )
            if k in outputs
        ),
        next(iter(outputs)),
    )
    task = execution.task_type or _legacy_task(algorithm, choice)
    name = outputs[choice]
    label = execution.label_column
    columns = [name]
    if execution.example:
        columns.append("row_id")
    identity = getattr(execution, "evaluation_id", None)
    treatment = getattr(execution, "treatment_column", None)
    actual = getattr(execution, "truth_column", None)
    columns = list(
        dict.fromkeys(
            [*columns, *(v for v in (label, identity, treatment, actual) if v)]
        )
    )
    remaining = _LIMIT
    pieces = []
    for fragment in manifest.fragments:
        if not remaining:
            break
        from .result_storage import reader

        with (
            reader(execution.output, fragment.name) as source,
            pq.ParquetFile(source) as file,
        ):
            for block in file.iter_batches(batch_size=4096, columns=columns):
                pieces.append(block.slice(0, remaining))
                remaining -= len(pieces[-1])
                if not remaining:
                    break
    import pyarrow as pa

    table = pa.Table.from_batches(pieces)
    values = np.asarray(table[name].to_pylist(), dtype=float)
    if values.ndim == 2 and values.shape[1] in (1, 2):
        values = values[:, -1]
    if values.ndim != 1 or not np.isfinite(values).all():
        return {**result, "unavailable": True}
    classification = task in ("classification", "binary_classification")
    if classification and algorithm in ("dnn", "pu"):
        values = 1 / (1 + np.exp(-np.clip(values, -700, 700)))
    result["evaluated"] = len(values)
    if algorithm == "kmeans":
        labels, counts = np.unique(values, return_counts=True)
        result["clusters"] = {
            str(int(k)): int(n) for k, n in zip(labels[:100], counts[:100])
        }
        return result
    result["distribution"] = _histogram(values)
    if algorithm == "x_learner" and choice == "cate":
        result["cohorts"] = cohorts(values)
    if identity:
        keys = table[identity]
        if (
            keys.null_count
            or len(keys.unique()) != len(keys)
            or len(keys) != manifest.rows
        ):
            return {**result, "unavailable": True}
    truth = None
    if execution.example:
        source = Path(execution.request.input.source.path)
        truth = _truth(source.with_name("truth.parquet"), table["row_id"].to_numpy())
    if not label and truth is None:
        return result
    target = label or ("elevation" if algorithm == "linear_regression" else "label")
    if (
        algorithm == "x_learner"
        and truth is not None
        and "outcome" in truth.column_names
    ):
        target = "outcome"
    y = (truth if truth is not None else table)[target].to_numpy().astype(float)
    if not np.isfinite(y).all():
        return result
    if algorithm == "x_learner":
        if truth is not None or (treatment and choice == "cate"):
            groups = (
                truth["treatment"].to_numpy()
                if truth is not None
                else table[treatment].to_numpy()
            )
            gain = uplift(y, values, groups)
            if not gain:
                result["evaluation_reason"] = (
                    "Uplift requires binary outcomes and both treatment groups."
                )
            result.update(gain)
    elif task == "regression":
        result.update(regression(y, values))
    elif (
        classification and choice != "label" and values.min() >= 0 and values.max() <= 1
    ):
        measured = {}
        if algorithm != "pu" or truth is not None:
            measured = binary(y, values)
        elif actual:
            measured = binary(table[actual].to_numpy(), values)
            if not measured:
                result["evaluation_reason"] = (
                    "Independent truth must contain only binary labels."
                )
        result.update(measured)
        if algorithm == "pu" and execution.class_prior:
            from tributo.algorithms.builtin.tabular_torch.pu_metrics import (
                compute_pu_metrics,
            )

            observed = truth["positive"].to_numpy() if truth is not None else y
            if np.isin(observed, [0, 1]).all():
                result["pu"] = {
                    "prior": execution.class_prior,
                    "observed": float(observed.mean()),
                    "independent_truth": bool(measured),
                }
            if np.isin(observed, [0, 1]).all() and np.unique(observed).size == 2:
                result.setdefault("metrics", {}).update(
                    compute_pu_metrics(observed, values, execution.class_prior)
                )
    json.dumps(result, allow_nan=False)
    return result
