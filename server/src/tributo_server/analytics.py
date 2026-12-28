"""Read-only Studio analytics based on recorded attempts and confirmed receipts."""

import json
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, time, timedelta
from math import isfinite
from typing import Any, Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import sqlalchemy as sa
from fastapi import APIRouter, Query

from tributo.training.config import apply_dot_overrides

from .monitoring import metric_history, recorded_points
from .platform_store import PlatformStore, revisions
from .run_store import TERMINAL, attempts, latest_attempt_id, runs
from .tributo_platform_worker.contracts import PlatformError

_RUN = sa.and_(runs.c.project == attempts.c.project, runs.c.id == attempts.c.run_id)
_TRAIN = sa.func.coalesce(runs.c.request["kind"].as_string(), "training") == "training"
_EXEC = attempts.c.execution
_RECEIPT = attempts.c.receipt
TRAIN_REVISION = sa.func.coalesce(
    _EXEC["dataset_revisions"]["train"].as_string(),
    _EXEC["inputs"]["train"]["mapping"]["revision"].as_string(),
)


def effective_parameters(config: dict, tuning: dict | None) -> dict:
    """Reconstruct the final fit without modifying the submitted configuration."""
    overrides = (tuning or {}).get("parameters")
    return apply_dot_overrides(config, overrides) if overrides else config


def tuning_view(tuning: dict | None) -> dict | None:
    """Keep exact parameter tokens and identify the winner before browser rounding."""
    if not tuning or not tuning.get("trials") or not tuning.get("parameters"):
        return tuning
    best = tuning["parameters"]
    trials = []
    best_index = None
    for index, trial in enumerate(tuning["trials"]):
        params = trial.get("parameters")
        if params is None and len(best) == 1:
            # Older example receipts only stored the single parameter value.
            params = {next(iter(best)): trial.get("parameter")}
        score = trial.get("score")
        if (
            best_index is None
            and score is not None
            and score == tuning.get("objective_value", score)
            and params == best
        ):
            best_index = index
        trials.append({**trial, "parameters_json": json.dumps(params, allow_nan=False)})
    return {
        **tuning,
        "parameters_json": json.dumps(best, allow_nan=False),
        "best_index": best_index,
        "trials": trials,
    }


def assets_query(project: str, versions: sa.Table, *columns):
    """A Bundle is an asset even before registration."""
    return (
        sa.select(*columns)
        .select_from(attempts)
        .join(runs, _RUN)
        .outerjoin(
            versions,
            sa.and_(
                versions.c.project == attempts.c.project,
                versions.c.attempt_id == attempts.c.id,
            ),
        )
        .where(
            attempts.c.project == project,
            _TRAIN,
            attempts.c.state == "succeeded",
            _RECEIPT["status"].as_string() == "succeeded",
            _RECEIPT["bundle"]["canonical_uri"].as_string() != "",
        )
    )


def _duration(start: int | None, end: int | None) -> float | None:
    return float(end - start) / 1000 if start and end and end >= start else None


def _final(metrics: dict | None) -> dict[str, float]:
    result = {}
    for name, value in (metrics or {}).items():
        if isinstance(value, list) and value:
            value = value[-1]
        if type(value) in (int, float) and isfinite(value):
            result[name] = value
    return result


def _example(algorithm: str) -> str:
    return "Criteo Uplift" if algorithm == "x_learner" else "Covertype"


def dataset_names(store: PlatformStore, rows: list[dict]) -> None:
    """Resolve dataset names in one query and retain the original version."""
    identifiers = {
        UUID(str(row["dataset_revision"]))
        for row in rows
        if row.get("dataset_revision")
    }
    labels = {}
    if identifiers:
        with store.engine.connect() as db:
            statement = sa.select(
                revisions.c.revision,
                revisions.c.payload["name"].as_string(),
                revisions.c.payload["version"].as_integer(),
            ).where(
                revisions.c.project == store.project,
                revisions.c.kind.in_(("dataset_plan", "dataset")),
                revisions.c.revision.in_(identifiers),
            )
            for revision, name, version in db.execute(statement):
                labels[str(revision)] = f"{name} · v{version}" if version else name
    for row in rows:
        revision = row.get("dataset_revision")
        row["dataset_name"] = (
            row.get("example_dataset") or _example(row["algorithm"])
            if row.get("example")
            else labels.get(str(revision), str(revision)[:8] if revision else None)
        )


def training_summaries(
    store: PlatformStore, rows: list[Mapping[str, Any]]
) -> list[dict]:
    if not rows:
        return []
    query = (
        sa.select(
            attempts.c.run_id,
            attempts.c.id,
            attempts.c.state,
            _EXEC["algorithm"].as_string().label("algorithm"),
            _EXEC["example"].as_boolean().label("example"),
            _EXEC["example_dataset"].as_string().label("example_dataset"),
            TRAIN_REVISION.label("dataset_revision"),
            attempts.c.monitor["started_ms"].as_numeric(20, 0).label("started"),
            attempts.c.monitor["ended_ms"].as_numeric(20, 0).label("ended"),
            _RECEIPT["metrics"].label("metrics"),
            _RECEIPT["bundle"]["canonical_uri"].as_string().label("uri"),
        )
        .select_from(runs)
        .join(attempts, sa.and_(_RUN, attempts.c.id == latest_attempt_id()))
        .where(
            runs.c.project == store.project,
            runs.c.id.in_([r["id"] for r in rows]),
            _TRAIN,
        )
    )
    with store.engine.connect() as db:
        by_run = {item.run_id: item for item in db.execute(query)}
    result = []
    for row in rows:
        item = by_run.get(row["id"])
        if not item:
            continue
        result.append(
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "state": item.state,
                "profile_revision": row["request"].get("profile_revision"),
                "algorithm": item.algorithm or row["request"].get("algorithm"),
                "attempt_id": item.id,
                "example": item.example,
                "example_dataset": item.example_dataset,
                "dataset_revision": item.dataset_revision,
                "duration": _duration(item.started, item.ended),
                "metrics": _final(item.metrics),
                "has_model": bool(item.uri and item.state == "succeeded"),
                "search_only": (row["request"].get("search") or {}).get("action")
                == "search",
            }
        )
    dataset_names(store, result)
    return result


def _summary(
    store: PlatformStore, versions: sa.Table, area: str, days: int, zone: ZoneInfo
):
    models = area == "models"
    inference = area == "predictions"
    today = datetime.now(zone).date()
    start = today - timedelta(days=days - 1)
    calendar = {(start + timedelta(days=i)): Counter() for i in range(days)}
    totals = Counter()
    algorithms = Counter()
    storage = Counter()
    algorithm = _EXEC["algorithm"].as_string().label("algorithm")
    if models:
        query = assets_query(
            store.project,
            versions,
            attempts.c.check_after.label("stamp"),
            algorithm,
            versions.c.id.label("version"),
            versions.c.details["batch_supported"].as_boolean().label("batch"),
            _RECEIPT["bundle"]["canonical_uri"].as_string().label("uri"),
        )
    else:
        query = (
            sa.select(
                runs.c.created_at.label("stamp"),
                algorithm,
                attempts.c.state,
                *(_prediction_columns() if inference else ()),
                attempts.c.monitor["started_ms"].as_numeric(20, 0).label("started"),
                attempts.c.monitor["ended_ms"].as_numeric(20, 0).label("ended"),
            )
            .select_from(runs)
            .join(attempts, sa.and_(_RUN, attempts.c.id == latest_attempt_id()))
            .where(
                runs.c.project == store.project,
                (runs.c.request["kind"].as_string() == "prediction")
                if inference
                else _TRAIN,
                runs.c.created_at >= datetime.combine(start, time.min, zone),
                runs.c.created_at
                < datetime.combine(today + timedelta(days=1), time.min, zone),
            )
        )
    with store.engine.connect() as db:
        for row in db.execute(query):
            bucket = calendar.get(row.stamp.astimezone(zone).date())
            totals["total"] += 1
            algorithms[row.algorithm or "Unknown"] += 1
            if models:
                storage[
                    "S3"
                    if row.uri.lower().startswith("s3://")
                    else "Local / mounted"
                    if row.uri.startswith(("/", "file:"))
                    else "Other"
                ] += 1
                totals["registered"] += int(bool(row.version))
                totals["batch"] += int(bool(row.batch))
                if bucket is not None:
                    bucket["total"] += 1
            else:
                state = row.state if row.state in TERMINAL else "active"
                duration = (
                    _duration(row.started, row.ended) if row.state in TERMINAL else None
                )
                for counts in (totals, bucket):
                    if counts is not None:
                        counts[state] += 1
                        if (
                            inference
                            and state == "succeeded"
                            and row.status == "succeeded"
                        ):
                            counts["rows"] += int(row.rows or 0)
                            if row.seconds and row.seconds > 0 and row.rows is not None:
                                counts["timed_rows"] += int(row.rows)
                                counts["processing_seconds"] += float(row.seconds)
                        if duration is not None:
                            counts["seconds"] += duration
                            counts["timed"] += 1
    return {
        "totals": dict(totals),
        "algorithms": dict(algorithms),
        "storage": dict(storage),
        "days": [{"date": day, **dict(values)} for day, values in calendar.items()],
    }


def _prediction_columns():
    return (
        _RECEIPT["status"].as_string().label("status"),
        _RECEIPT["sink"]["rows_written"].as_numeric(20, 0).label("rows"),
        _RECEIPT["evaluation"]["seconds"].as_float().label("seconds"),
    )


def prediction_summaries(store: PlatformStore, offset: int):
    statement = (
        sa.select(
            runs.c.id,
            runs.c.created_at,
            attempts.c.state,
            attempts.c.id.label("attempt_id"),
            _EXEC["doris_output"].as_string().label("doris_output"),
            _EXEC["algorithm"].as_string().label("algorithm"),
            _EXEC["model_version"].as_string().label("model_version"),
            _EXEC["example"].as_boolean().label("example"),
            _EXEC["example_dataset"].as_string().label("example_dataset"),
            _EXEC["dataset_revision"].as_string().label("dataset_revision"),
            _EXEC["request"]["input"]["source"]["type"]
            .as_string()
            .label("source_type"),
            attempts.c.monitor["started_ms"].as_numeric(20, 0).label("started"),
            attempts.c.monitor["ended_ms"].as_numeric(20, 0).label("ended"),
            _RECEIPT["evaluation"]["throughput"].as_float().label("throughput"),
            *_prediction_columns(),
        )
        .select_from(runs)
        .join(attempts, sa.and_(_RUN, attempts.c.id == latest_attempt_id()))
        .where(
            runs.c.project == store.project,
            runs.c.request["kind"].as_string() == "prediction",
        )
        .order_by(runs.c.created_at.desc(), runs.c.id.desc())
        .offset(offset)
        .limit(100)
    )
    results = []
    with store.engine.connect() as db:
        for item in db.execute(statement).mappings():
            row = dict(item)
            if row["state"] != "succeeded" or row["status"] != "succeeded":
                row["rows"] = row["throughput"] = row["seconds"] = None
            if row["rows"] is not None:
                row["rows"] = int(row["rows"])
            row["duration"] = _duration(row.pop("started"), row.pop("ended"))
            row.pop("status")
            results.append(row)
    dataset_names(store, results)
    return results


def _predictions(store: PlatformStore, version: UUID):
    return (
        sa.select(
            attempts.c.id,
            attempts.c.number,
            attempts.c.run_id,
            attempts.c.state,
            runs.c.created_at,
            _EXEC["dataset_revision"].as_string().label("dataset_revision"),
            _EXEC["example"].as_boolean().label("example"),
            _EXEC["example_dataset"].as_string().label("example_dataset"),
            _EXEC["algorithm"].as_string().label("algorithm"),
            _EXEC["label_column"].as_string().label("label"),
            _EXEC["treatment_column"].as_string().label("treatment"),
            _EXEC["request"]["input"]["source"]["snapshot_id"]
            .as_string()
            .label("snapshot"),
            _EXEC["request"]["input"]["transforms"]["steps"].label("input_steps"),
            _RECEIPT["status"].as_string().label("status"),
            _RECEIPT["model_version"].as_string().label("receipt_version"),
            _RECEIPT["sink"]["rows_written"].as_numeric(20, 0).label("rows"),
            _RECEIPT["evaluation"].label("evaluation"),
        )
        .select_from(attempts)
        .join(runs, _RUN)
        .where(
            attempts.c.project == store.project,
            runs.c.request["kind"].as_string() == "prediction",
            _EXEC["model_version"].as_string() == str(version),
        )
        .order_by(runs.c.created_at.desc(), attempts.c.number.desc(), attempts.c.id)
    )


def _evaluation(row, version: UUID):
    if (
        row.state == "succeeded"
        and row.status == "succeeded"
        and row.receipt_version == str(version)
    ):
        return row.evaluation
    return None


def _benchmark(row, evaluation: dict, split=None) -> str | None:
    # Only complete, repeatable evaluation splits with a known task and target can be ranked.
    if (
        not row.rows
        or evaluation.get("evaluated") != row.rows
        or evaluation.get("unavailable")
    ):
        return None
    metrics = evaluation.get("metrics") or {}
    task = (
        "binary"
        if "Accuracy" in metrics
        else "regression"
        if "RMSE" in metrics
        else "uplift"
        if "AUUC" in metrics
        else None
    )
    if not task or row.algorithm == "pu":
        return None
    if task == "uplift" and not row.example:
        if not row.treatment:
            return None
        task = f"uplift/{row.treatment}"
    if row.example:
        target = "elevation" if row.algorithm == "linear_regression" else "label"
        dataset = row.example_dataset or _example(row.algorithm)
        if row.algorithm == "x_learner" and dataset == "Covertype":
            return f"Covertype-v2/{task}/outcome/{row.rows}"
        return f"{dataset}-v1/{task}/{target}/{row.rows}"
    if (
        row.dataset_revision
        and row.label
        and split
        and split.get("role") == "test"
        and split.get("rows") == row.rows
        and split.get("files")
        and split.get("id")
    ):
        return f"split/{split['id']}/{task}/{row.label}/{row.rows}"
    if row.dataset_revision and row.snapshot and row.label:
        # A pinned snapshot fixes the source, not the rows returned by Limit.
        if any(step.get("type") == "limit" for step in row.input_steps or ()):
            return None
        return f"{row.dataset_revision}/{row.snapshot}/{task}/{row.label}/{row.rows}"
    return None


def _history(store: PlatformStore, version: UUID):
    result = []
    with store.engine.connect() as db:
        rows = db.execute(_predictions(store, version)).all()
        ids = {
            UUID(row.dataset_revision)
            for row in rows
            if row.dataset_revision and not row.snapshot
        }
        splits = (
            {
                str(key): value
                for key, value in db.execute(
                    sa.select(revisions.c.revision, revisions.c.payload["split"]).where(
                        revisions.c.project == store.project,
                        revisions.c.kind == "dataset_plan",
                        revisions.c.revision.in_(ids),
                    )
                )
            }
            if ids
            else {}
        )
        for row in rows:
            evaluation = _evaluation(row, version)
            result.append(
                {
                    "id": row.id,
                    "number": row.number,
                    "run_id": row.run_id,
                    "state": row.state,
                    "created_at": row.created_at,
                    "example": row.example,
                    "example_dataset": row.example_dataset,
                    "algorithm": row.algorithm,
                    "dataset_revision": row.dataset_revision,
                    "label": row.label,
                    "rows": int(row.rows)
                    if evaluation and row.rows is not None
                    else None,
                    "has_evaluation": bool(evaluation),
                    "benchmark": _benchmark(
                        row, evaluation, splits.get(row.dataset_revision)
                    )
                    if evaluation
                    else None,
                    **(
                        {
                            key: evaluation.get(key)
                            for key in ("seconds", "throughput", "metrics", "evaluated")
                        }
                        if evaluation
                        else {}
                    ),
                }
            )
    dataset_names(store, result)
    return result


def _feature_rows(store, execution, dataset_revision):
    role = (execution.get("sdk_inputs") or {}).get("train") or {}
    if not role:
        role = execution.get("inputs", {}).get("train", {}).get("mapping", {})
    features = role.get("features", [])
    if execution.get("algorithm") == "x_learner":
        features = execution["config"].get("data", {}).get("feature_columns", features)
    types = {}
    steps = []
    if execution.get("example"):
        types = dict.fromkeys(features, "float32")
    if dataset_revision:
        kind = (
            "dataset_plan"
            if (execution.get("dataset_revisions") or {}).get("train")
            else "dataset"
        )
        try:
            data = store.read(kind, dataset_revision)
        except PlatformError:
            data = {}
        types = {
            c["name"]: c.get("type")
            for c in data.get("schema", data.get("schema_columns", []))
        }
        steps = [
            s
            for s in data.get("definition", {}).get("steps", [])
            if s.get("enabled", True)
        ]
    return {
        "features": [{"name": name, "type": types.get(name)} for name in features],
        "label": role.get("label"),
        "weight": role.get("sample_weight"),
        "steps": steps,
        "preprocessing": execution.get("preprocessing"),
    }


def analytics_routes(store: PlatformStore, versions: sa.Table):
    router = APIRouter(prefix="/analytics")

    @router.get("/{area}")
    def dashboard(
        area: Literal["training", "models", "predictions"],
        days: int = 30,
        timezone: str = Query("UTC", min_length=1, max_length=128),
    ):
        if days not in (7, 30, 90):
            raise PlatformError("Choose 7, 30 or 90 days.", 422)
        try:
            zone = ZoneInfo(timezone)
        except (ValueError, ZoneInfoNotFoundError):
            raise PlatformError("Unknown time zone.", 422) from None
        return _summary(store, versions, area, days, zone)

    @router.get("/models/{attempt_id}")
    def model_analysis(attempt_id: UUID):
        query = assets_query(
            store.project,
            versions,
            versions.c.id.label("version"),
            attempts.c.execution,
            attempts.c.monitor,
            TRAIN_REVISION.label("dataset_revision"),
            _RECEIPT["tuning"].label("tuning"),
            _RECEIPT["metrics"].label("metrics"),
            _RECEIPT["bundle"]["bundle_id"].as_string().label("bundle_id"),
        ).where(attempts.c.id == attempt_id)
        with store.engine.connect() as db:
            row = db.execute(query).one_or_none()
        if row is None:
            raise PlatformError("Model unavailable.", 404)
        execution = row.execution
        config = effective_parameters(execution.get("config") or {}, row.tuning)
        monitor = row.monitor or {}
        return {
            "attempt_id": attempt_id,
            "algorithm": execution["algorithm"],
            "bundle_id": row.bundle_id,
            "version": row.version,
            "metrics": row.metrics or {},
            "metric_points": recorded_points(
                metric_history(store, attempt_id, monitor)
            ),
            "duration": _duration(monitor.get("started_ms"), monitor.get("ended_ms")),
            "library_input": bool(
                (execution.get("dataset_revisions") or {}).get("train")
            ),
            "parameters": {
                key: value
                for key, value in config.items()
                if key not in ("output", "ray")
            },
            "tuning": tuning_view(row.tuning),
            **_feature_rows(store, execution, row.dataset_revision),
            "predictions": _history(store, row.version) if row.version else [],
        }

    @router.get("/models/{attempt_id}/evaluations/{prediction_id}")
    def evaluation(attempt_id: UUID, prediction_id: UUID):
        with store.engine.connect() as db:
            version = db.scalar(
                assets_query(store.project, versions, versions.c.id).where(
                    attempts.c.id == attempt_id
                )
            )
            if version:
                row = db.execute(
                    _predictions(store, version).where(attempts.c.id == prediction_id)
                ).one_or_none()
                if row and (result := _evaluation(row, version)):
                    return result
        raise PlatformError("Evaluation unavailable", 404)

    return router
