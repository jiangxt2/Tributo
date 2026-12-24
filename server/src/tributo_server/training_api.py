"""Resolve and authorize Studio requests before persisting a Ray attempt."""

import hashlib
import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter
from pydantic import Field
from ray.dashboard.modules.job.pydantic_models import JobDetails

from tributo._common.submission_id import generate_submission_id
from tributo.algorithms.api.models import (
    _credential_paths as _algorithm_credential_paths,
)
from tributo.config import AlgorithmInputConfig
from tributo.data.refs import _credential_paths as _data_credential_paths

from . import catalog
from .bindings import validate_binding
from .platform_probe import ProbeClient
from .platform_store import PlatformStore
from .run_store import AttemptSpec, RunStore
from .training_controller import owns_job
from .tributo_platform_worker.contracts import (
    BindingInput,
    DatasetInput,
    DatasetRevision,
    Deployment,
    Name,
    PlatformError,
    PlatformModel,
    RuntimeProfile,
    SourceRevision,
)
from .tributo_platform_worker.training import (
    LOG_EVENTS,
    LOG_PREFIX,
    Algorithm,
    TrainingExecution,
    TrainingInput,
    TrainingRole,
)


class TrainingRequest(PlatformModel):
    version: Literal[1] = 1
    request_key: Name
    binding_revision: UUID | None = None
    algorithm: Algorithm | None = None
    sdk_inputs: dict[TrainingRole, AlgorithmInputConfig] | None = None
    profile_revision: UUID
    config: dict[str, Any]
    workers: int = Field(gt=0, le=1024)
    cpus_per_worker: float = Field(gt=0, le=1024)


def _check_client_config(config: dict[str, Any]) -> None:
    try:
        leaked = _algorithm_credential_paths(config) or _data_credential_paths(config)
    except ValueError:
        raise PlatformError(
            "The SDK configuration contains an invalid URI.", 422
        ) from None
    if leaked:
        raise PlatformError(
            "Configure credentials in the runtime or a storage profile.", 422
        )
    output = config.get("output")
    if isinstance(output, dict) and "checkpoint_evaluation" in output:
        raise PlatformError(
            "output.checkpoint_evaluation: unavailable in Studio submission.", 422
        )


def _digest(request: TrainingRequest) -> str:
    try:
        payload = json.dumps(
            request.model_dump(mode="json", exclude={"request_key"}),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    except ValueError:
        raise PlatformError(
            "Training parameters must be finite JSON values.", 422
        ) from None
    if len(payload) > 64 * 1024:
        raise PlatformError("Training configuration exceeds the supported size.", 422)
    return hashlib.sha256(payload).hexdigest()


def _attempt_view(row: Mapping[str, Any]) -> dict[str, Any]:
    execution = TrainingExecution.model_validate(row["execution"])
    output = execution.config.get("output", {})
    ray = execution.config.get("ray", {})
    model = execution.config.get("model", {})
    training = execution.config.get("training", {})
    return {
        "id": row["id"],
        "number": row["number"],
        "submission_id": row["submission_id"],
        "state": row["state"],
        "cancel_requested": row["cancel_requested_at"] is not None,
        "diagnostic": row["diagnostic"],
        "first_error": row["first_error"],
        "stages": row["stages"],
        "bundle_root": output.get("bundle_uri"),
        "storage_path": ray.get("storage_path"),
        "receipt": row["receipt"],
        "configuration_json": json.dumps(
            execution.config, ensure_ascii=False, indent=2
        ),
        "profile": execution.profile.model_dump(
            mode="json", include={"name", "revision", "kind"}
        ),
        "comparison": {
            "algorithm": execution.algorithm,
            "objective": model.get("objective") if isinstance(model, dict) else None,
            "rounds": training.get("num_rounds")
            if isinstance(training, dict)
            else None,
            "workers": execution.workers,
            "cpus_per_worker": execution.cpus_per_worker,
            "input_revisions": {
                role: bound.mapping.revision for role, bound in execution.inputs.items()
            },
        },
    }


def _run_draft(row: Mapping[str, Any], request: Mapping[str, Any]) -> dict[str, Any]:
    execution = TrainingExecution.model_validate(row["execution"])
    configuration = deepcopy(execution.config)
    for section, field in (("output", "bundle_uri"), ("ray", "storage_path")):
        occurrence = configuration.get(section)
        if isinstance(occurrence, dict):
            occurrence.pop(field, None)
    return {
        "algorithm": execution.algorithm,
        "configuration_json": json.dumps(configuration, ensure_ascii=False, indent=2),
        "binding_revision": request.get("binding_revision"),
        "profile_revision": execution.profile.revision,
        "workers": execution.workers,
        "cpus_per_worker": execution.cpus_per_worker,
        "roles": {
            role: bound.mapping.model_dump(mode="json")
            for role, bound in execution.inputs.items()
        },
        "sdk_inputs_json": json.dumps(
            execution.model_dump(mode="json", include={"sdk_inputs"})["sdk_inputs"],
            ensure_ascii=False,
            indent=2,
        )
        if execution.sdk_inputs is not None
        else None,
    }


def training_routes(
    platform: PlatformStore,
    deployment: Deployment,
    source: Callable[[UUID], SourceRevision],
    dataset: Callable[[UUID], DatasetRevision],
    resolve_profile: Callable[[UUID], RuntimeProfile],
) -> APIRouter:
    router = APIRouter(prefix="/runs")
    store = RunStore(platform)

    def prepare(run_id: UUID, body: TrainingRequest, digest: str) -> AttemptSpec:
        _check_client_config(body.config)
        inputs: dict[TrainingRole, TrainingInput] = {}
        algorithm = body.algorithm
        if body.binding_revision is not None:
            if body.sdk_inputs is not None:
                raise PlatformError("Choose a saved binding or SDK inputs.", 422)
            saved = platform.read("binding", body.binding_revision)
            binding = BindingInput.model_validate(
                {
                    "workflow": saved["workflow"],
                    "roles": saved["roles"],
                    "configuration": body.config,
                }
            )
            if binding.workflow not in ("xgboost", "x_learner") or (
                algorithm is not None and algorithm != binding.workflow
            ):
                raise PlatformError(
                    "Select a binding for the chosen training algorithm.", 422
                )
            algorithm = binding.workflow
            revisions = {
                role: dataset(mapping.revision)
                for role, mapping in binding.roles.items()
            }
            validate_binding(binding, revisions)
            inputs = {
                role: TrainingInput(
                    dataset=DatasetInput.model_validate(
                        item.model_dump(include=set(DatasetInput.model_fields))
                    ),
                    source=source(item.source_revision),
                    mapping=binding.roles[role],
                )
                for role, item in revisions.items()
                if role in ("train", "validation")
            }
        elif algorithm is None or not body.sdk_inputs or "train" not in body.sdk_inputs:
            raise PlatformError(
                "Choose a training algorithm and provide SDK train inputs.", 422
            )
        else:
            registration = catalog.default_fit(algorithm)
            if (
                registration is None
                or not catalog.validate(registration, body.config).valid
            ):
                raise PlatformError(
                    "The SDK rejected the algorithm configuration.", 422
                )
        profile = resolve_profile(body.profile_revision)
        target = deployment.clusters[profile.target]
        attempt_id = uuid4()
        submission_id = generate_submission_id(
            "platform-train", str(run_id), str(attempt_id)
        )
        try:
            cluster_id = ProbeClient(target.dashboard).cluster_id()
        except Exception:
            raise PlatformError(
                "The selected Ray cluster identity is unavailable.", 503
            ) from None
        execution = TrainingExecution(
            project=deployment.project,
            run_id=run_id,
            attempt_id=attempt_id,
            submission_id=submission_id,
            request_digest=digest,
            cluster_id=cluster_id,
            profile=profile,
            algorithm=algorithm,
            config=body.config,
            inputs=inputs,
            sdk_inputs=body.sdk_inputs,
            workers=body.workers,
            cpus_per_worker=body.cpus_per_worker,
        )
        return AttemptSpec(attempt_id, submission_id, execution.model_dump(mode="json"))

    @router.post("", status_code=202)
    def submit(body: TrainingRequest) -> dict[str, UUID]:
        _check_client_config(body.config)
        try:
            for item in (body.sdk_inputs or {}).values():
                item.ingestion.source_json_for_remote_transport()
        except ValueError:
            raise PlatformError(
                "Configure ingestion credentials in the runtime or a storage profile.",
                422,
            ) from None
        digest = _digest(body)
        existing = store.find_request(body.request_key, digest)
        if existing is not None:
            return {"id": existing}
        run_id = uuid4()
        attempt = prepare(run_id, body, digest)
        saved = store.create(
            run_id, body.request_key, digest, body.model_dump(mode="json"), attempt
        )
        return {"id": saved}

    @router.get("")
    def history(dataset_revision: UUID | None = None) -> list[dict[str, Any]]:
        return [
            {
                **{field: row[field] for field in ("id", "created_at", "state")},
                "algorithm": row["request"].get("algorithm"),
                "profile_revision": row["request"].get("profile_revision"),
            }
            for row in store.list(dataset_revision=dataset_revision)
        ]

    @router.get("/{run_id}")
    def detail(run_id: UUID) -> dict[str, Any]:
        run, attempts = store.read(run_id)
        return {
            "id": run_id,
            "created_at": run["created_at"],
            "attempts": [_attempt_view(row) for row in attempts],
        }

    @router.get("/{run_id}/draft")
    def copy_as_draft(run_id: UUID, attempt_id: UUID | None = None) -> dict[str, Any]:
        run, attempts = store.read(run_id)
        attempt = next(
            (row for row in attempts if attempt_id is None or row["id"] == attempt_id),
            None,
        )
        if attempt is None:
            raise PlatformError("The selected Attempt was not found.", 404)
        return _run_draft(attempt, run["request"])

    def attempt_record(run_id: UUID, attempt_id: UUID) -> Mapping[str, Any]:
        _, attempts = store.read(run_id)
        matched = next(
            (attempt for attempt in attempts if attempt["id"] == attempt_id), None
        )
        if matched is None:
            raise PlatformError("The selected Attempt was not found.", 404)
        return matched

    def owned_job(row: Mapping[str, Any]) -> tuple[ProbeClient, JobDetails] | None:
        execution = TrainingExecution.model_validate(row["execution"])
        target = deployment.clusters.get(execution.profile.target)
        if target is None or (target.instance, target.environment) != (
            execution.profile.instance,
            execution.profile.environment,
        ):
            return None
        try:
            client = ProbeClient(target.dashboard)
            info = client.get_job_info(execution.submission_id)
            if owns_job(client, execution, info):
                return client, info
        except Exception:
            pass
        return None

    @router.get("/{run_id}/attempts/{attempt_id}/timing")
    def timing(run_id: UUID, attempt_id: UUID) -> dict[str, Any]:
        matched = attempt_record(run_id, attempt_id)
        job = owned_job(matched)
        info = job[1] if job else None
        return {
            "started_ms": info.start_time if info else None,
            "ended_ms": info.end_time if info else None,
            "cancel_requested_at": matched["cancel_requested_at"],
            "confirmed_at": matched["check_after"]
            if matched["state"] == "succeeded"
            else None,
        }

    @router.get("/{run_id}/attempts/{attempt_id}/logs")
    def logs(run_id: UUID, attempt_id: UUID) -> dict[str, Any]:
        matched = attempt_record(run_id, attempt_id)
        diagnostics = [matched["diagnostic"]] if matched["diagnostic"] else []
        job = owned_job(matched)
        if job is None:
            return {"available": False, "lines": diagnostics}
        try:
            raw = job[0].get_job_logs(matched["submission_id"])
        except Exception:
            return {"available": False, "lines": diagnostics}
        allowed = {LOG_PREFIX + event: event for event in LOG_EVENTS}
        return {
            "available": True,
            "lines": [allowed[line] for line in raw.splitlines() if line in allowed]
            + diagnostics,
        }

    @router.post("/{run_id}/cancel", status_code=202)
    def cancel(run_id: UUID) -> dict[str, UUID]:
        store.cancel(run_id)
        return {"id": run_id}

    @router.post("/{run_id}/retry", status_code=202)
    def retry(run_id: UUID) -> dict[str, UUID]:
        run, attempts = store.read(run_id)
        if attempts[0]["state"] not in ("failed", "cancelled"):
            raise PlatformError("Only a failed or cancelled run can be retried.")
        request = TrainingRequest.model_validate(run["request"])
        store.retry(run_id, prepare(run_id, request, run["request_digest"]))
        return {"id": run_id}

    @router.post("/{run_id}/recheck-result", status_code=202)
    def recheck_result(run_id: UUID) -> dict[str, UUID]:
        store.recheck_result(run_id)
        return {"id": run_id}

    return router
