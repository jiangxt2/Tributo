"""Authenticated metadata routes shared by Studio and downstream workflows."""

from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Query
from pydantic import Field

from . import source_metadata
from .analytics import analytics_routes
from .bindings import validate_binding
from .connections import connection_routes
from .data_export import export_routes
from .dataset_library import dataset_routes
from .demo import demo_activity
from .insights import insight_routes
from .model_api import model_routes, versions
from .platform_probe import ProbeEvidence, ProbeRequest, probe
from .platform_store import PlatformStore
from .prediction_api import prediction_routes
from .run_store import TERMINAL, run_activity
from .serving_api import serving_routes
from .training_api import training_routes
from .tributo_platform_worker.contracts import (
    AlgorithmName,
    BindingInput,
    Column,
    DatasetInput,
    DatasetRevision,
    Deployment,
    Dialect,
    Identifier,
    PlatformError,
    PlatformModel,
    ProfileInput,
    RuntimeProfile,
    SourceInput,
    SourceRevision,
    source_target,
)
from .workspace import check_and_record, draft_routes


class SourceSummary(SourceInput):
    id: UUID
    revision: UUID
    dialect: Dialect | None = None


class DatasetRecord(DatasetRevision):
    filters_json: str

    @classmethod
    def from_revision(cls, dataset: DatasetRevision) -> "DatasetRecord":
        # Keep SDK scalar tokens intact through browser JSON parsing.
        return cls.model_validate(
            {
                **dataset.model_dump(),
                "filters_json": dataset.filters.model_dump_json(indent=2),
            }
        )


class RuntimeCheck(PlatformModel):
    dataset_revision: UUID
    algorithm: AlgorithmName = "xgboost"
    workers: int = Field(default=1, gt=0, le=1024)
    cpus_per_worker: float = Field(default=1, gt=0, le=1024)


class ActivityDay(PlatformModel):
    day: date
    training: dict[str, int] = Field(default_factory=dict)
    prediction: dict[str, int] = Field(default_factory=dict)
    algorithms: dict[str, int] = Field(default_factory=dict)
    rows: int | None = None


class StudioPreferences(PlatformModel):
    default_profile_id: UUID | None = None
    locale: Literal["en", "zh-CN"] = "en"
    theme: Literal["light", "dark", "system"] = "system"
    density: Literal["compact", "comfortable"] = "comfortable"
    navigation: Literal["expanded", "collapsed"] = "expanded"


class StudioPreferenceResponse(PlatformModel):
    scope: Literal["project"] = "project"
    preferences: StudioPreferences


def platform_routes(
    store: PlatformStore,
    deployment: Deployment,
    *,
    demo_enabled: bool = False,
    manual_connections: bool = False,
    start_runtime: Callable[[], None] | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/platform")
    router.include_router(connection_routes(store, deployment, manual_connections))
    router.include_router(draft_routes(store))
    router.include_router(
        dataset_routes(store, deployment, manual_connections, start_runtime)
    )
    router.include_router(analytics_routes(store, versions))
    if deployment.prediction_output is not None:
        router.include_router(insight_routes(store, deployment, start_runtime))

    @router.get("/overview")
    def overview(
        days: int = 7,
        demo: bool = False,
        timezone: Annotated[str, Query(min_length=1, max_length=128)] = "UTC",
    ) -> list[ActivityDay]:
        if days not in (7, 30):
            raise PlatformError("Choose a 7 or 30 day range.", 422)
        try:
            zone = ZoneInfo(timezone)
        except (ValueError, ZoneInfoNotFoundError) as exc:
            raise PlatformError("Unknown time zone.", 422) from exc
        start = datetime.now(zone).date() - timedelta(days=days - 1)
        if demo:
            if not demo_enabled:
                raise PlatformError("Demo charts are disabled.", 404)
            return [
                ActivityDay(day=start + timedelta(days=i), **values)
                for i, values in enumerate(demo_activity(store.engine, days))
            ]
        activity = [ActivityDay(day=start + timedelta(days=i)) for i in range(days)]
        for row in run_activity(store, start, days, zone):
            day = activity[(row["day"] - start).days]
            counts = day.prediction if row["kind"] == "prediction" else day.training
            state = row["state"] if row["state"] in TERMINAL else "in_progress"
            counts[state] = counts.get(state, 0) + row["total"]
            if row["kind"] == "training" and row["algorithm"]:
                name = row["algorithm"]
                day.algorithms[name] = day.algorithms.get(name, 0) + row["total"]
            if (
                row["kind"] == "prediction"
                and state == "succeeded"
                and row["rows_written"] is not None
            ):
                index = (row["day"] - start).days
                activity[index] = day.model_copy(
                    update={"rows": (day.rows or 0) + int(row["rows_written"])}
                )
        return activity

    @router.get("/preferences", response_model_exclude_none=True)
    def get_preferences() -> StudioPreferenceResponse:
        return StudioPreferenceResponse(
            preferences=StudioPreferences.model_validate(store.read_preferences())
        )

    @router.patch("/preferences", response_model_exclude_none=True)
    def update_preferences(body: StudioPreferences) -> StudioPreferenceResponse:
        if body.default_profile_id is not None and not store.revision_ids(
            "profile", body.default_profile_id
        ):
            raise PlatformError("Select a runtime profile in this project.", 422)
        updated = store.update_preferences(
            body.model_dump(mode="json", exclude_unset=True)
        )
        return StudioPreferenceResponse(
            preferences=StudioPreferences.model_validate(updated)
        )

    def source(revision: UUID) -> SourceRevision:
        value = SourceRevision.model_validate(store.read("source", revision))
        source_target(deployment, value)
        return value

    def dataset(revision: UUID) -> DatasetRevision:
        value = DatasetRevision.model_validate(store.read("dataset", revision))
        target = source_target(deployment, source(value.source_revision))
        actual = {
            column.name: column
            for column in source_metadata.list_columns(
                target, value.table, selected=value.columns
            )
        }
        for column in value.schema_columns:
            observed = actual.get(column.name)
            if (
                observed is None
                or observed.type != column.type
                or (
                    column.nullable is not None
                    and observed.nullable is not None
                    and column.nullable != observed.nullable
                )
            ):
                raise PlatformError(
                    f"Column {column.name} is missing or changed. Confirm the schema in a new revision."
                )
        return value

    @router.get("/targets")
    def targets() -> dict[str, Any]:
        return {
            "sources": sorted(deployment.sources),
            "clusters": sorted(deployment.clusters),
            **(
                {
                    "runtime_kinds": {
                        name: target.runtime_kind
                        for name, target in deployment.clusters.items()
                    }
                }
                if deployment.clusters
                else {}
            ),
        }

    @router.get("/sources")
    def sources() -> list[SourceSummary]:
        return [
            SourceSummary.model_validate(
                {
                    **{
                        key: value
                        for key, value in row.items()
                        if key != "target_config"
                    },
                    "dialect": (row.get("target_config") or {}).get("dialect"),
                }
            )
            for row in store.list("source")
            if not row.get("removed")
        ]

    def save_source(body: SourceInput, entity: UUID | None = None) -> SourceSummary:
        target = deployment.sources.get(body.target)
        if target is None:
            raise PlatformError("Select an authorized source target.", 422)
        source_metadata.check_connection(target)
        saved = store.save(
            "source",
            {**body.model_dump(), "target_config": target.model_dump()},
            entity=entity,
        )
        return SourceSummary(
            id=saved["id"],
            revision=saved["revision"],
            dialect=target.dialect,
            **body.model_dump(),
        )

    @router.post("/sources", status_code=201)
    def create_source(body: SourceInput) -> SourceSummary:
        return save_source(body)

    @router.put("/sources/{entity}")
    def revise_source(entity: UUID, body: SourceInput) -> SourceSummary:
        return save_source(body, entity)

    @router.post("/sources/{revision}/check")
    def check_source(revision: UUID):
        saved = source(revision)
        return check_and_record(
            store,
            revision,
            saved,
            lambda: source_metadata.check_connection(saved.target_config),
        )

    @router.get("/sources/{revision}/tables")
    def tables(
        revision: UUID, prefix: Annotated[str, Query(max_length=128)] = ""
    ) -> list[str]:
        return source_metadata.list_tables(source(revision).target_config, prefix)

    @router.get("/sources/{revision}/tables/{table}/columns")
    def columns(
        revision: UUID,
        table: Identifier,
        prefix: Annotated[str, Query(max_length=128)] = "",
    ) -> tuple[Column, ...]:
        return source_metadata.list_columns(
            source(revision).target_config, table, prefix=prefix
        )

    @router.get("/datasets")
    def datasets() -> list[DatasetRecord]:
        return [
            DatasetRecord.from_revision(DatasetRevision.model_validate(row))
            for row in store.list("dataset")
        ]

    def save_dataset(body: DatasetInput, entity: UUID | None = None) -> DatasetRevision:
        available = {
            column.name: column
            for column in source_metadata.list_columns(
                source(body.source_revision).target_config,
                body.table,
                selected=body.columns,
            )
        }
        for name in body.columns:
            if name not in available:
                raise PlatformError(f"Column {name} is no longer visible.")
        selected = [available[name].model_dump() for name in body.columns]
        return DatasetRevision.model_validate(
            store.save(
                "dataset",
                {**body.model_dump(mode="json"), "schema_columns": selected},
                entity=entity,
            )
        )

    @router.post("/datasets", status_code=201)
    def create_dataset(body: DatasetInput) -> DatasetRecord:
        return DatasetRecord.from_revision(save_dataset(body))

    @router.put("/datasets/{entity}")
    def revise_dataset(entity: UUID, body: DatasetInput) -> DatasetRecord:
        return DatasetRecord.from_revision(save_dataset(body, entity))

    @router.get("/datasets/{revision}")
    def read_dataset(revision: UUID) -> DatasetRecord:
        return DatasetRecord.from_revision(dataset(revision))

    @router.get("/datasets/{revision}/revisions")
    def dataset_revisions(revision: UUID) -> list[UUID]:
        record = DatasetRevision.model_validate(store.read("dataset", revision))
        return store.revision_ids("dataset", record.id)

    @router.post("/bindings", status_code=201)
    def save_binding(body: BindingInput) -> dict[str, Any]:
        revisions = {mapping.revision for mapping in body.roles.values()}
        selected = {revision: dataset(revision) for revision in revisions}
        inputs = {
            str(role): selected[mapping.revision]
            for role, mapping in body.roles.items()
        }
        descriptor = validate_binding(body, inputs)
        return store.save(
            "binding",
            {
                **body.model_dump(mode="json", exclude={"configuration"}),
                "input_binding": descriptor,
            },
        )

    @router.get("/bindings")
    def bindings(workflow: AlgorithmName) -> list[dict[str, Any]]:
        return [
            {"revision": row["revision"], "roles": row["roles"]}
            for row in store.list("binding")
            if row["workflow"] == workflow
        ]

    @router.get("/bindings/{revision}")
    def read_binding(revision: UUID) -> dict[str, Any]:
        saved = store.read("binding", revision)
        for revision_id in {mapping["revision"] for mapping in saved["roles"].values()}:
            dataset(UUID(revision_id))
        return saved

    @router.get("/profiles")
    def profiles() -> list[RuntimeProfile]:
        return [
            present_profile(RuntimeProfile.model_validate(row))
            for row in store.list("profile")
        ]

    def present_profile(profile: RuntimeProfile) -> RuntimeProfile:
        target = deployment.clusters.get(profile.target)
        if (
            target is None
            or (profile.instance, profile.environment)
            != (target.instance, target.environment)
            or (profile.kind is not None and profile.kind != target.runtime_kind)
        ):
            return profile.model_copy(update={"prediction_available": False})
        return profile.model_copy(
            update={
                "kind": target.runtime_kind,
                "prediction_available": deployment.can_predict(target),
                "doris_outputs": tuple(target.doris_outputs)
                if deployment.can_predict(target)
                else (),
                "prediction_storage": (
                    "s3" if target.prediction.storage_profile else "shared"
                )
                if target.prediction
                else None,
            }
        )

    def save_profile(body: ProfileInput, entity: UUID | None = None) -> RuntimeProfile:
        target = deployment.clusters.get(body.target)
        if target is None:
            raise PlatformError("Select an authorized Ray target.", 422)
        return RuntimeProfile.model_validate(
            store.save(
                "profile",
                {
                    **body.model_dump(),
                    "instance": target.instance,
                    "environment": target.environment,
                    "kind": target.runtime_kind,
                },
                entity=entity,
            )
        )

    @router.post("/profiles", status_code=201)
    def create_profile(body: ProfileInput) -> RuntimeProfile:
        return present_profile(save_profile(body))

    @router.put("/profiles/{entity}")
    def revise_profile(entity: UUID, body: ProfileInput) -> RuntimeProfile:
        return present_profile(save_profile(body, entity))

    def resolve_profile(revision: UUID) -> RuntimeProfile:
        profile = RuntimeProfile.model_validate(store.read("profile", revision))
        target = deployment.clusters.get(profile.target)
        if (
            target is None
            or (target.instance, target.environment)
            != (
                profile.instance,
                profile.environment,
            )
            or (profile.kind is not None and profile.kind != target.runtime_kind)
        ):
            raise PlatformError(
                "The Ray target changed. Save a new runtime profile revision."
            )
        return profile.model_copy(update={"kind": target.runtime_kind})

    @router.get("/profiles/{revision}")
    def read_profile(revision: UUID) -> RuntimeProfile:
        return present_profile(resolve_profile(revision))

    @router.post("/profiles/{revision}/check")
    def check_profile(revision: UUID, body: RuntimeCheck) -> dict[str, Any]:
        profile = resolve_profile(revision)
        selected = dataset(body.dataset_revision)
        pinned = source(selected.source_revision)
        if start_runtime:
            start_runtime()
        target = deployment.clusters[profile.target]
        result = probe(
            target.dashboard,
            ProbeRequest(
                project=deployment.project,
                instance=target.instance,
                environment=target.environment,
                source=pinned,
                algorithm=body.algorithm,
                dataset=DatasetInput.model_validate(
                    selected.model_dump(include=set(DatasetInput.model_fields))
                ),
            ),
        )
        return {
            "profile_revision": profile.revision,
            "instance": profile.instance,
            "environment": profile.environment,
            "dataset_revision": selected.revision,
            "evidence": result.model_dump(mode="json"),
            "resources": capacity(result, body),
        }

    if deployment.clusters:
        router.include_router(export_routes(store, deployment))
        router.include_router(
            training_routes(
                store,
                deployment,
                source,
                dataset,
                resolve_profile,
                start_runtime,
                manual_connections,
            )
        )
        if any(deployment.can_predict(item) for item in deployment.clusters.values()):
            router.include_router(
                prediction_routes(
                    store,
                    deployment,
                    resolve_profile,
                    start_runtime,
                    manual_connections,
                )
            )
    if any(t.serving for t in deployment.clusters.values()):
        router.include_router(serving_routes(store, deployment))
    router.include_router(model_routes(store))
    return router


def capacity(evidence: ProbeEvidence, body: RuntimeCheck) -> str:
    if not evidence.worker_cpus:
        return "unknown"
    slots = sum(int(cpus / body.cpus_per_worker) for cpus in evidence.worker_cpus)
    return "sufficient_capacity" if slots >= body.workers else "insufficient_capacity"
