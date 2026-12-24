"""Authenticated metadata routes shared by Studio and downstream workflows."""

from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Query
from pydantic import Field

from . import source_metadata
from .bindings import validate_binding
from .model_api import model_routes
from .platform_probe import ProbeEvidence, ProbeRequest, probe
from .platform_store import PlatformStore
from .prediction_api import prediction_routes
from .training_api import training_routes
from .tributo_platform_worker.contracts import (
    BindingInput,
    BindingWorkflow,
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
    algorithm: Literal["xgboost", "x_learner"] = "xgboost"
    workers: int = Field(default=1, gt=0, le=1024)
    cpus_per_worker: float = Field(default=1, gt=0, le=1024)


class StudioPreferences(PlatformModel):
    locale: Literal["en", "zh-CN"] = "en"
    theme: Literal["light", "dark", "system"] = "system"
    density: Literal["compact", "comfortable"] = "comfortable"
    navigation: Literal["expanded", "collapsed"] = "expanded"


class StudioPreferenceResponse(PlatformModel):
    scope: Literal["project"] = "project"
    preferences: StudioPreferences


def platform_routes(store: PlatformStore, deployment: Deployment) -> APIRouter:
    router = APIRouter(prefix="/platform")

    @router.get("/preferences")
    def get_preferences() -> StudioPreferenceResponse:
        return StudioPreferenceResponse(
            preferences=StudioPreferences.model_validate(store.read_preferences())
        )

    @router.patch("/preferences")
    def update_preferences(body: StudioPreferences) -> StudioPreferenceResponse:
        updated = store.update_preferences(body.model_dump(exclude_unset=True))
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
    def check_source(revision: UUID) -> dict[str, bool]:
        source_metadata.check_connection(source(revision).target_config)
        return {"connected": True}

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
    def bindings(workflow: BindingWorkflow) -> list[dict[str, Any]]:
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
                "prediction_available": deployment.prediction_output is not None
                and target.supports_local_prediction,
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
        target = deployment.clusters[profile.target]
        selected = dataset(body.dataset_revision)
        pinned = source(selected.source_revision)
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
        router.include_router(
            training_routes(store, deployment, source, dataset, resolve_profile)
        )
        if deployment.prediction_output is not None:
            router.include_router(prediction_routes(store, deployment, resolve_profile))
    router.include_router(model_routes(store))
    return router


def capacity(evidence: ProbeEvidence, body: RuntimeCheck) -> str:
    if not evidence.worker_cpus:
        return "unknown"
    slots = sum(int(cpus / body.cpus_per_worker) for cpus in evidence.worker_cpus)
    return "sufficient_capacity" if slots >= body.workers else "insufficient_capacity"
