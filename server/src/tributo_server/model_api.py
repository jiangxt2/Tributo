"""Register model versions from confirmed training attempts."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid4

import sqlalchemy as sa
from fastapi import APIRouter
from sqlalchemy.dialects.postgresql import JSONB, insert

from tributo.exporting.bundle_reader import BundleReader
from tributo.exporting.capabilities import get_default_capability_registry
from tributo.exporting.models import BundleRef

from .platform_store import PlatformStore, metadata
from .run_store import RunStore
from .tributo_platform_worker.contracts import Identifier, PlatformError, PlatformModel
from .tributo_platform_worker.training import TrainingExecution, TrainingReceipt

versions = sa.Table(
    "platform_model_versions",
    metadata,
    sa.Column("project", sa.String(128), primary_key=True),
    sa.Column("id", sa.Uuid(), primary_key=True),
    sa.Column("attempt_id", sa.Uuid(), nullable=False),
    sa.Column("details", JSONB, nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)
aliases = sa.Table(
    "platform_model_aliases",
    metadata,
    sa.Column("project", sa.String(128), primary_key=True),
    sa.Column("name", sa.String(128), primary_key=True),
    sa.Column("version_id", sa.Uuid(), nullable=False),
)


class ModelRegistration(PlatformModel):
    run_id: UUID
    attempt_id: UUID


class AliasTarget(PlatformModel):
    version_id: UUID


def _bundle_details(bundle: BundleRef) -> dict[str, Any]:
    uri = urlsplit(bundle.canonical_uri)
    if (
        uri.scheme not in ("", "file")
        or uri.netloc
        or uri.query
        or uri.fragment
        or not Path(unquote(uri.path) if uri.scheme else uri.path).is_absolute()
    ):
        raise PlatformError(
            "Select an absolute local Bundle produced by training.", 422
        )
    reader = BundleReader()
    try:
        manifest, raw = reader.read_manifest_with_bytes(bundle)
        with reader.open_artifact(
            bundle, role="inference", manifest=manifest, manifest_bytes=raw
        ) as artifact:
            descriptor = artifact.descriptor
    except (ValueError, OSError, KeyError, RuntimeError):
        raise PlatformError(
            "The Bundle failed inference artifact verification.", 422
        ) from None
    registry = get_default_capability_registry()
    try:
        capability = registry.for_flavor(descriptor.flavor_id)
    except KeyError:
        batch_supported = False
    else:
        batch_supported = (
            capability.batch and descriptor.format in capability.format_ids
        )
    return {
        "bundle": bundle.model_dump(mode="json"),
        "flavor": descriptor.flavor_id,
        "batch_supported": batch_supported,
        "input_signature": manifest.input_signature.model_dump(mode="json"),
        "output_signature": manifest.output_signature.model_dump(mode="json"),
    }


def _view(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "attempt_id": row["attempt_id"],
        "created_at": row["created_at"],
        **row["details"],
    }


def model_routes(platform: PlatformStore) -> APIRouter:
    router = APIRouter(prefix="/models")

    @router.get("")
    def list_versions() -> dict[str, Any]:
        project = platform.project
        with platform.engine.connect() as connection:
            registered = connection.execute(
                sa.select(versions)
                .where(versions.c.project == project)
                .order_by(versions.c.created_at.desc(), versions.c.id)
            ).mappings()
            mapped = connection.execute(
                sa.select(aliases.c.name, aliases.c.version_id)
                .where(aliases.c.project == project)
                .order_by(aliases.c.name)
            )
            return {
                "versions": [_view(row) for row in registered],
                "aliases": {row.name: row.version_id for row in mapped},
            }

    @router.post("")
    def register(body: ModelRegistration) -> dict[str, Any]:
        project = platform.project
        run, history = RunStore(platform).read(body.run_id)
        attempt = next((row for row in history if row["id"] == body.attempt_id), None)
        if attempt is None or attempt["state"] != "succeeded":
            raise PlatformError("Select a confirmed successful training Attempt.", 422)
        try:
            execution = TrainingExecution.model_validate(attempt["execution"])
            receipt = TrainingReceipt.model_validate(attempt["receipt"])
        except ValueError:
            raise PlatformError(
                "The training receipt or execution is invalid.", 422
            ) from None
        if (
            execution.project != project
            or receipt.run_id != body.run_id
            or receipt.attempt_id != body.attempt_id
            or receipt.submission_id != attempt["submission_id"]
            or receipt.request_digest != run["request_digest"]
            or receipt.status != "succeeded"
            or receipt.bundle is None
        ):
            raise PlatformError(
                "The training receipt does not match this Attempt.", 422
            )
        details = {
            **_bundle_details(receipt.bundle),
            "run_id": str(body.run_id),
            "algorithm": execution.algorithm,
            "request_digest": receipt.request_digest,
            "binding_revision": run["request"].get("binding_revision"),
            "metrics": receipt.metrics,
        }
        with platform.engine.begin() as connection:
            connection.execute(
                insert(versions)
                .values(
                    project=project,
                    id=uuid4(),
                    attempt_id=body.attempt_id,
                    details=details,
                    created_at=sa.func.now(),
                )
                .on_conflict_do_nothing(
                    index_elements=[versions.c.project, versions.c.attempt_id]
                )
            )
            row = (
                connection.execute(
                    sa.select(versions).where(
                        versions.c.project == project,
                        versions.c.attempt_id == body.attempt_id,
                    )
                )
                .mappings()
                .one()
            )
        return _view(row)

    @router.put("/aliases/{name}")
    def set_alias(name: Identifier, body: AliasTarget) -> AliasTarget:
        project = platform.project
        with platform.engine.begin() as connection:
            version = connection.scalar(
                sa.select(versions.c.id).where(
                    versions.c.project == project, versions.c.id == body.version_id
                )
            )
            if version is None:
                raise PlatformError("The selected model version was not found.", 404)
            connection.execute(
                insert(aliases)
                .values(project=project, name=name, version_id=version)
                .on_conflict_do_update(
                    index_elements=[aliases.c.project, aliases.c.name],
                    set_={"version_id": version},
                )
            )
        return body

    return router
