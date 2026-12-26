"""Versioned logical datasets shared by Studio training and inference."""

from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query
from pydantic import Field

from tributo.data.refs import _credential_paths
from tributo.data.source_config import apply_source_projection

from .bindings import _numeric
from .connections import (
    Connection,
    Database,
    Iceberg,
    Selection,
    resolve_selection,
    safe_location,
)
from .dataset_pipeline import Definition, compile_plan, schema, summary
from .dataset_preview import MAX_ROWS, iceberg_table, read_sample, resources, target
from .platform_store import PlatformStore
from .run_store import RunStore
from .tributo_platform_worker.contracts import (
    Deployment,
    Identifier,
    PlatformError,
    PlatformModel,
)

KIND = "dataset_plan"


class DatasetRole(PlatformModel):
    dataset_revision: UUID
    features: list[Identifier] = Field(min_length=1, max_length=128)
    label: Identifier | None = None
    sample_weight: Identifier | None = None


@contextmanager
def _safe_read():
    try:
        yield
    except PlatformError:
        raise
    except ImportError as exc:
        raise PlatformError(
            "Install the driver for this connection type.", 422
        ) from exc
    except Exception as exc:
        raise PlatformError(
            "Cannot read this dataset. Check the connection, resource and permissions.",
            422,
        ) from exc


def _inspect(store, deployment, plan, preview=False):
    with _safe_read():
        if _credential_paths(plan.model_dump(mode="json")):
            raise PlatformError("Use credential references in the connection.", 422)
        raw, request, ref, spec, snapshot = read_sample(
            store, deployment, plan.connection, MAX_ROWS if preview else 0
        )
        pipeline, preprocessing, table = compile_plan(plan, raw, preview)
        projected = apply_source_projection(request.source, plan.columns)
        ingestion = request.model_copy(
            update={"source": projected, "transforms": pipeline}
        )
        ingestion.source_json_for_remote_transport()
        result = {
            "source_name": spec.name or spec.location,
            "kind": spec.kind,
            "input_schema": schema(raw),
            "schema": schema(table),
            "snapshot": snapshot,
            "preprocessing": preprocessing,
        }
        if preview:
            result["before"] = summary(raw.select(plan.columns))
            result["after"] = summary(table)
        return result, ingestion, ref


def _authorize(choice, manual):
    if not manual and not choice.managed:
        raise PlatformError("Select a deployment-owned connection.", 403)


def resolve_dataset(store, deployment, revision, *, manual):
    row = store.read(KIND, revision)
    head = store.revision_ids(KIND, row["id"])[0]
    if row.get("removed") or store.read(KIND, head).get("removed"):
        raise PlatformError("Dataset was removed.", 404)
    plan = Definition.model_validate(row["definition"])
    _authorize(plan.connection, manual)
    info, ingestion, ref = _inspect(store, deployment, plan)
    expected = {c["name"]: c["type"] for c in row["input_schema"]}
    actual = {c["name"]: c["type"] for c in info["input_schema"]}
    for col in plan.columns:
        if expected[col] != actual.get(col):
            raise PlatformError(
                f"Dataset column {col} changed. Save a new revision.", 422
            )
    return row, ingestion, ref


def check_types(row, features, preprocessing=None):
    types = {column["name"]: column["type"] for column in row["schema"]}
    encoded = {
        name
        for step in (preprocessing or {}).get("steps", [])
        if step["name"] in ("OrdinalEncoder", "OneHotEncoder")
        for name in step["kwargs"]["columns"]
    }
    for name in features:
        if name and name not in encoded and not _numeric(types.get(name, "")):
            raise PlatformError("Cast or encode non-numeric model columns.", 422)


def check_fields(row, features, others=(), preprocessing=None):
    names = {column["name"] for column in row["schema"]}
    if any(col and col not in names for col in [*features, *others]):
        raise PlatformError("Mapped columns are missing from the dataset output.", 422)
    if row["definition"].get("label") in features:
        raise PlatformError("Keep the dataset label separate from features.", 422)
    check_types(row, features, row["preprocessing"] or preprocessing)
    if row["preprocessing"] and list(features) != row["definition"]["features"]:
        raise PlatformError(
            "Use the dataset's ordered features for fitted preprocessing.", 422
        )


def _location(spec: Connection, choice: Selection) -> str | None:
    resource = choice.resource.strip()
    if isinstance(spec, Database):
        database = spec.database or ("default" if spec.kind == "clickhouse" else None)
        schema = spec.database_schema or "public" if spec.kind == "postgresql" else None
        table = ".".join(part for part in (database, schema, resource) if part)
        return safe_location(f"{spec.location}/{table}")
    if isinstance(spec, Iceberg):
        return safe_location(f"{spec.catalog}.{resource}")
    return safe_location(spec.location.rstrip("/") + "/" + resource)


def dataset_routes(store: PlatformStore, deployment: Deployment, manual: bool):
    router = APIRouter(prefix="/dataset-library")

    def present(row, cache: dict[tuple[bool, UUID], Connection]):
        # Reconstruct legacy records from the pinned revision. Never open a source here.
        try:
            choice = Selection.model_validate(row["definition"]["connection"])
            _authorize(choice, manual)
            key = (choice.managed, choice.revision)
            if key not in cache:
                cache[key] = target(store, deployment, choice)
            spec = cache[key]
            return {
                **row,
                "location": _location(spec, choice),
                **(
                    {"catalog_uri": safe_location(spec.uri)}
                    if isinstance(spec, Iceberg)
                    else {}
                ),
            }
        except (PlatformError, ValueError):
            # A missing or revoked connection must not hide other datasets.
            return {**row, "location": None}

    @router.get("")
    def listing():
        cache: dict[tuple[bool, UUID], Connection] = {}
        return [
            present(row, cache) for row in store.list(KIND) if not row.get("removed")
        ]

    @router.post("/resources")
    def browse(
        choice: Selection, namespace: Annotated[str, Query(max_length=512)] = ""
    ):
        _authorize(choice, manual)
        with _safe_read():
            return resources(store, deployment, choice, namespace)

    @router.post("/schema")
    def describe(choice: Selection):
        _authorize(choice, manual)
        with _safe_read():
            table, _, _, _, snapshot = read_sample(store, deployment, choice)
            return {"columns": schema(table), "snapshot": snapshot}

    @router.post("/preview")
    def preview(plan: Definition):
        _authorize(plan.connection, manual)
        return _inspect(store, deployment, plan, True)[0]

    @router.post("", status_code=201)
    def save(plan: Definition, base: UUID | None = None):
        _authorize(plan.connection, manual)
        entity = None
        version = 1
        if base:
            previous = store.read(KIND, base)
            if previous.get("removed"):
                raise PlatformError("Dataset was removed.", 404)
            entity = previous["id"]
            version = previous["version"] + 1
        details, _, _ = _inspect(store, deployment, plan)
        definition = plan.model_dump(mode="json", exclude_none=True)
        if plan.connection.snapshot_id is not None:
            definition["connection"]["snapshot_id"] = str(plan.connection.snapshot_id)
        saved = store.save(
            KIND,
            {
                **details,
                "name": plan.name,
                "definition": definition,
                "version": version,
                "updated_at": datetime.now(UTC).isoformat(),
            },
            entity=entity,
            expected=base,
        )
        return present(saved, {})

    @router.get("/{revision}/iceberg")
    def iceberg_metadata(revision: UUID):
        row = store.read(KIND, revision)
        if row.get("removed") or row.get("kind") != "iceberg":
            raise PlatformError("Iceberg dataset not found.", 404)
        choice = Selection.model_validate(row["definition"]["connection"])
        _authorize(choice, manual)
        with _safe_read():
            request, _ = resolve_selection(store, deployment, choice)
            if request.source.type != "iceberg":
                raise PlatformError("Iceberg dataset not found.", 404)
            handle, snapshot = iceberg_table(request, choice)
            return {
                "storage_location": safe_location(handle.location()),
                "snapshot": snapshot,
            }

    @router.get("/{revision}")
    def detail(revision: UUID):
        row = store.read(KIND, revision)
        if row.get("removed"):
            raise PlatformError("Dataset was removed.", 404)
        versions = [
            store.read(KIND, key) for key in store.revision_ids(KIND, row["id"])
        ]
        history = sorted(
            [v for v in versions if not v.get("removed")],
            key=lambda r: r["version"],
            reverse=True,
        )
        related = []
        for kind in ("training", "prediction"):
            for run in RunStore(store, kind=kind).list(dataset_revision=revision):
                related.append(
                    {
                        "kind": kind,
                        "id": run["id"],
                        "state": run["state"],
                        "created_at": run["created_at"],
                    }
                )
        return {
            **present(row, {}),
            "history": [
                {k: v[k] for k in ("version", "revision", "updated_at", "definition")}
                for v in history
            ],
            "runs": related,
            "removed": any(v.get("removed") for v in versions),
        }

    @router.delete("/{revision}")
    def remove(revision: UUID):
        current = store.read(KIND, revision)
        store.save(
            KIND,
            {"removed": True, "name": current["name"]},
            entity=current["id"],
            expected=revision,
        )
        return {"removed": True}

    return router
