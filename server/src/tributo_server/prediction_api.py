"""Submit and retrieve local predictions through the platform run lifecycle."""

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import sqlalchemy as sa
from fastapi import APIRouter
from pydantic import Field, model_validator

from tributo._common.submission_id import generate_submission_id
from tributo.data import IngestionRequest, ParquetSourceConfig
from tributo.exporting.models import BundleRef
from tributo.inference.contracts import (
    BundleModelReference,
    InferenceRequest,
    InputBindingSpec,
    OutputBindingSpec,
    ParquetResultSinkRequest,
    PreprocessingInput,
    RayExecutionPolicy,
)

from .model_api import aliases, versions
from .platform_probe import ProbeClient
from .platform_store import PlatformStore
from .run_store import AttemptSpec, RunStore
from .tributo_platform_worker.contracts import (
    Deployment,
    Identifier,
    PlatformError,
    PlatformModel,
    RuntimeProfile,
)
from .tributo_platform_worker.prediction import (
    PredictionExecution,
    PredictionReceipt,
    read_fragments,
)


class PredictionRequest(PlatformModel):
    request_key: str = Field(min_length=1, max_length=112)
    profile_revision: UUID
    model_version: UUID | None = None
    alias: Identifier | None = None
    input_path: Path
    input_binding: InputBindingSpec
    output_binding: OutputBindingSpec
    preprocessing: PreprocessingInput | None = None

    @model_validator(mode="after")
    def validate_selection(self):
        if (self.model_version is None) == (self.alias is None):
            raise ValueError("Choose a model version or alias.")
        if not self.input_path.is_absolute():
            raise ValueError("Use an absolute local Parquet input path.")
        return self


def prediction_routes(
    platform: PlatformStore,
    deployment: Deployment,
    resolve_profile: Callable[[UUID], RuntimeProfile],
) -> APIRouter:
    router = APIRouter(prefix="/predictions")
    store = RunStore(platform, kind="prediction")
    root = deployment.prediction_output
    assert root is not None

    def select_model(body: PredictionRequest) -> tuple[UUID, BundleRef]:
        with platform.engine.connect() as connection:
            version_id = body.model_version
            if body.alias is not None:
                version_id = connection.scalar(
                    sa.select(aliases.c.version_id).where(
                        aliases.c.project == platform.project,
                        aliases.c.name == body.alias,
                    )
                )
            details = connection.scalar(
                sa.select(versions.c.details).where(
                    versions.c.project == platform.project,
                    versions.c.id == version_id,
                )
            )
        if version_id is None or details is None:
            raise PlatformError("The selected model version was not found.", 404)
        if not details["batch_supported"]:
            raise PlatformError("The Bundle has no declared batch capability.", 422)
        return version_id, BundleRef.model_validate(details["bundle"])

    def prepare(
        run_id: UUID,
        body: PredictionRequest,
        digest: str,
        *,
        cluster_id: str | None = None,
    ) -> AttemptSpec:
        model_id, bundle = select_model(body)
        profile = resolve_profile(body.profile_revision)
        target = deployment.clusters[profile.target]
        if urlsplit(target.dashboard).hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise PlatformError(
                "Local predictions require a loopback Ray Jobs target.", 422
            )
        try:
            observed_cluster = ProbeClient(target.dashboard).cluster_id()
        except Exception:
            raise PlatformError(
                "The selected Ray cluster is unavailable.", 503
            ) from None
        if cluster_id is not None and observed_cluster != cluster_id:
            raise PlatformError("The pinned Ray cluster instance changed.")
        attempt_id = uuid4()
        submission_id = generate_submission_id("infer", str(run_id), str(attempt_id))
        try:
            request = InferenceRequest(
                model=BundleModelReference.from_bundle_ref(bundle),
                input=IngestionRequest(
                    source=ParquetSourceConfig(path=str(body.input_path)),
                    engine="tributo.ray_data",
                ),
                input_binding=body.input_binding,
                output_binding=body.output_binding,
                preprocessing=body.preprocessing,
                result_sink=ParquetResultSinkRequest(uri=str(root / str(attempt_id))),
                execution=RayExecutionPolicy(concurrency=1),
                run_id=str(run_id),
            )
        except ValueError:
            raise PlatformError(
                "The SDK rejected the prediction configuration.", 422
            ) from None
        execution = PredictionExecution(
            project=platform.project,
            run_id=run_id,
            attempt_id=attempt_id,
            submission_id=submission_id,
            request_digest=digest,
            cluster_id=observed_cluster,
            profile=profile,
            model_version=model_id,
            bundle_id=bundle.bundle_id,
            request=request,
        )
        return AttemptSpec(attempt_id, submission_id, execution.model_dump(mode="json"))

    @router.post("", status_code=202)
    def submit(body: PredictionRequest) -> dict[str, UUID]:
        digest = hashlib.sha256(body.model_dump_json().encode()).hexdigest()
        key = f"prediction:{body.request_key}"
        existing = store.find_request(key, digest)
        if existing is not None:
            return {"id": existing}
        run_id = uuid4()
        attempt = prepare(run_id, body, digest)
        configuration = body.model_dump(mode="json")
        configuration.update(
            model_version=attempt.execution["model_version"], alias=None
        )
        payload = {"kind": "prediction", "configuration": configuration}
        return {"id": store.create(run_id, key, digest, payload, attempt)}

    @router.get("")
    def list_runs() -> list[dict[str, Any]]:
        return [
            {key: row[key] for key in ("id", "created_at", "state")}
            for row in store.list()
        ]

    @router.get("/{run_id}")
    def detail(run_id: UUID) -> dict[str, Any]:
        run, history = store.read(run_id)
        result = []
        for row in history:
            execution = PredictionExecution.model_validate(row["execution"])
            attempt = {
                key: row[key]
                for key in ("id", "number", "state", "submission_id", "diagnostic")
            }
            if row["state"] == "succeeded":
                try:
                    receipt = PredictionReceipt.model_validate(row["receipt"])
                    manifest = read_fragments(execution.output, receipt)
                except (ValueError, OSError):
                    attempt["diagnostic"] = (
                        "The published prediction result is unavailable."
                    )
                else:
                    attempt["result"] = {
                        "directory": str(execution.output),
                        "fragments": [item.name for item in manifest.fragments],
                        "rows": manifest.rows,
                    }
            result.append(attempt)
        return {
            "id": run_id,
            "model_version": run["request"]["configuration"]["model_version"],
            "attempts": result,
        }

    @router.post("/{run_id}/cancel", status_code=202)
    def cancel(run_id: UUID) -> dict[str, UUID]:
        store.cancel(run_id)
        return {"id": run_id}

    @router.post("/{run_id}/retry", status_code=202)
    def retry(run_id: UUID) -> dict[str, UUID]:
        run, history = store.read(run_id)
        body = PredictionRequest.model_validate(run["request"]["configuration"])
        attempt = prepare(
            run_id,
            body,
            run["request_digest"],
            cluster_id=history[0]["execution"]["cluster_id"],
        )
        store.retry(run_id, attempt)
        return {"id": run_id}

    @router.post("/{run_id}/recheck-result", status_code=202)
    def recheck_result(run_id: UUID) -> dict[str, UUID]:
        store.recheck_result(run_id)
        return {"id": run_id}

    return router
