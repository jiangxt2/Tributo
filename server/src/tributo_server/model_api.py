"""Register model versions from confirmed training attempts."""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid4

import sqlalchemy as sa
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Query

from tributo.exceptions import TributoError
from tributo.exporting.bundle_reader import BundleReader
from tributo.exporting.capabilities import get_default_capability_registry
from tributo.exporting.executor import FITTED_PREPROCESSING_FILES
from tributo.exporting.models import BundleRef
from tributo.inference.preprocessing import load_bundle_preprocessing
from tributo.training.features.ray_preprocessing import RayFittedPreprocessing

from .analytics import TRAIN_REVISION, assets_query, dataset_names, effective_parameters
from .platform_store import JSON_DOCUMENT, PlatformStore, UTCDateTime, metadata, upsert
from .run_store import RunStore, attempts, runs
from .tributo_platform_worker.contracts import Identifier, PlatformError, PlatformModel
from .tributo_platform_worker.training import TrainingExecution, TrainingReceipt

versions = sa.Table(
    "platform_model_versions",
    metadata,
    sa.Column("project", sa.String(128), primary_key=True),
    sa.Column("id", sa.Uuid(), primary_key=True),
    sa.Column("attempt_id", sa.Uuid(), nullable=False),
    sa.Column("details", JSON_DOCUMENT, nullable=False),
    sa.Column("created_at", UTCDateTime(), nullable=False),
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


def validate_model_destination(
    location: str, storage_profile: str | None = None
) -> None:
    """Allow only local files and credential-free SDK S3 destinations."""
    try:
        uri = urlsplit(location)
    except ValueError:
        raise PlatformError("Invalid model storage location.", 422) from None
    if storage_profile is not None and (
        not isinstance(storage_profile, str)
        or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}", storage_profile)
        or uri.scheme != "s3"
    ):
        raise PlatformError("Choose a named storage profile for S3 only.", 422)
    if uri.scheme == "s3":
        valid = bool(
            location.startswith("s3://")
            and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]{1,62}", uri.netloc)
            and uri.path.strip("/")
            and ".." not in Path(unquote(uri.path)).parts
            and "@" not in location
        )
    else:
        path = Path(unquote(uri.path) if uri.scheme else uri.path)
        valid = (
            uri.scheme in ("", "file")
            and not uri.netloc
            and path.is_absolute()
            and path != Path("/")
        )
    if not valid or uri.query or uri.fragment or "?" in location or "#" in location:
        raise PlatformError(
            "Use an absolute model directory or s3://bucket/prefix.", 422
        )


def _bundle_details(
    bundle: BundleRef, storage_profile: str | None = None
) -> dict[str, Any]:
    validate_model_destination(bundle.canonical_uri, storage_profile)
    reader = BundleReader()
    fitted = None
    try:
        manifest, raw = reader.read_manifest_with_bytes(
            bundle, storage_profile=storage_profile
        )
        with reader.open_artifact(
            bundle,
            role="inference",
            manifest=manifest,
            manifest_bytes=raw,
            storage_profile=storage_profile,
        ) as artifact:
            descriptor = artifact.descriptor
            for file in descriptor.files:
                if (
                    file.role == "aux"
                    and file.relative_path in FITTED_PREPROCESSING_FILES
                ):
                    if fitted is not None:
                        raise ValueError("Duplicate preprocessing state")
                    processor = load_bundle_preprocessing(
                        artifact.path_for(file.relative_path), file.sha256, unsafe=False
                    )
                    fitted = {
                        "raw": list(processor.raw_columns),
                        "output": list(processor.output_columns),
                        "digest": file.sha256,
                        "requires_trust": isinstance(
                            processor.state, RayFittedPreprocessing
                        )
                        and processor.state.state is not None,
                    }
    except (
        ValueError,
        OSError,
        KeyError,
        RuntimeError,
        TributoError,
        BotoCoreError,
        ClientError,
    ):
        raise PlatformError(
            "The Bundle failed inference artifact verification. Check its location and storage profile.",
            422,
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
        **({"fitted": fitted} if fitted else {}),
        "flavor": descriptor.flavor_id,
        "tree_shap": getattr(getattr(manifest, "explainability", None), "backend", None)
        == "tree",
        "task_type": manifest.source_info.task_type,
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


def register_model(platform: PlatformStore, body: ModelRegistration) -> dict[str, Any]:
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
        raise PlatformError("The training receipt does not match this Attempt.", 422)
    storage_profile = execution.config.get("output", {}).get("storage_profile")
    details = {
        **_bundle_details(receipt.bundle, storage_profile),
        **({"storage_profile": storage_profile} if storage_profile else {}),
        "run_id": str(body.run_id),
        "algorithm": execution.algorithm,
        "request_digest": receipt.request_digest,
        "binding_revision": run["request"].get("binding_revision"),
        "metrics": receipt.metrics,
    }
    if "train" in execution.dataset_revisions and execution.sdk_inputs:
        train = execution.sdk_inputs["train"]
        features = list(train.features)
        if execution.algorithm == "x_learner":
            features = list(execution.config["data"]["feature_columns"])
        details["dataset"] = {
            "revision": str(execution.dataset_revisions["train"]),
            "features": features,
            "preprocessing": execution.preprocessing,
        }
    if execution.algorithm == "pu":
        details["class_prior"] = execution.config.get("loss", {}).get("class_prior")
    if execution.example and execution.sdk_inputs:
        train_path = Path(execution.sdk_inputs["train"].ingestion.source.path)
        details["example"] = {
            "path": str(train_path.with_name("inference.parquet")),
            "features": list(execution.config["data"]["feature_columns"])
            if execution.algorithm == "x_learner"
            else list(execution.sdk_inputs["train"].features),
            "dataset": execution.example_dataset
            or ("Criteo Uplift" if execution.algorithm == "x_learner" else "Covertype"),
        }
    with platform.engine.begin() as connection:
        connection.execute(
            upsert(platform.engine, versions)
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

    @router.get("/assets")
    def list_assets(
        q: str = Query("", max_length=256),
        attempt_id: UUID | None = None,
        order: Literal["newest", "oldest"] = "newest",
        offset: int = Query(0, ge=0),
        limit: int = Query(20, ge=1, le=100),
    ) -> dict[str, Any]:
        """List delivered training Bundles, including attempts not yet registered."""
        project = platform.project
        receipt = attempts.c.receipt
        execution = attempts.c.execution
        bundle = receipt["bundle"]
        location = bundle["canonical_uri"].as_string()
        algorithm = execution["algorithm"].as_string()
        query = assets_query(
            project,
            versions,
            attempts.c.id.label("attempt_id"),
            attempts.c.run_id,
            attempts.c.number,
            runs.c.created_at,
            runs.c.request["binding_revision"].as_string().label("binding_revision"),
            algorithm.label("algorithm"),
            execution["profile"]["name"].as_string().label("profile"),
            execution["config"]["model"].label("model"),
            execution["config"]["training"].label("training"),
            TRAIN_REVISION.label("dataset_revision"),
            execution["example"].as_boolean().label("example"),
            execution["example_dataset"].as_string().label("example_dataset"),
            receipt["sdk_version"].as_string().label("sdk_version"),
            receipt["metrics"].label("metrics"),
            receipt["tuning"].label("tuning"),
            bundle.label("bundle"),
            versions.c.id.label("version_id"),
            versions.c.details,
        )
        if attempt_id is not None:
            query = query.where(attempts.c.id == attempt_id)
        if term := q.strip():
            query = query.where(
                sa.or_(
                    algorithm.icontains(term, autoescape=True),
                    versions.c.details["flavor"]
                    .as_string()
                    .icontains(term, autoescape=True),
                    location.icontains(term, autoescape=True),
                    bundle["bundle_id"].as_string().icontains(term, autoescape=True),
                )
            )
        sort = sa.desc if order == "newest" else sa.asc
        query = query.order_by(sort(runs.c.created_at), sort(attempts.c.id))
        with platform.engine.connect() as connection:
            rows = (
                connection.execute(query.offset(offset).limit(limit + 1))
                .mappings()
                .all()
            )
            ids = [row["version_id"] for row in rows[:limit] if row["version_id"]]
            names: dict[UUID, list[str]] = {}
            if ids:
                for alias in connection.execute(
                    sa.select(aliases.c.version_id, aliases.c.name)
                    .where(aliases.c.project == project, aliases.c.version_id.in_(ids))
                    .order_by(aliases.c.name)
                ):
                    names.setdefault(alias.version_id, []).append(alias.name)

        items = []
        for row in rows[:limit]:
            item = dict(row)
            details = item.pop("details") or {}
            parameters = effective_parameters(
                {k: item[k] for k in ("model", "training") if item[k] is not None},
                item.pop("tuning"),
            )
            for key in ("model", "training"):
                item[key] = parameters.get(key)
            for key in (
                "flavor",
                "storage_profile",
                "batch_supported",
                "tree_shap",
                "input_signature",
                "output_signature",
                "fitted",
            ):
                item[key] = details.get(key)
            item["aliases"] = names.get(item["version_id"], [])
            items.append(item)
        dataset_names(platform, items)
        return {"items": items, "has_more": len(rows) > limit}

    @router.post("")
    def register(body: ModelRegistration) -> dict[str, Any]:
        return register_model(platform, body)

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
                upsert(platform.engine, aliases)
                .values(project=project, name=name, version_id=version)
                .on_conflict_do_update(
                    index_elements=[aliases.c.project, aliases.c.name],
                    set_={"version_id": version},
                )
            )
        return body

    return router
