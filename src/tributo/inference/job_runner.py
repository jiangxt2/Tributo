"""Ray Jobs adapters for frozen inference plans."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

import ray
from pydantic import BaseModel, ConfigDict, Field
from ray.job_submission import JobStatus, JobSubmissionClient

from tributo._common import DEFAULT_DASHBOARD_URL, build_runtime_env
from tributo._common.ray_options import freeze_options, native_options, scopes
from tributo._common.retry import retry_with_exponential_backoff
from tributo._common.submission_id import generate_submission_id
from tributo.exceptions import JobConfigurationError
from tributo.inference.contracts import (
    BundleModelReference,
    InferenceRequest,
    ResolvedInference,
)
from tributo.inference.resolver import InferenceResolver
from tributo.ray_jobs import RayJobSubmission, _submit_ray_job_with_client
from tributo.runtime import RuntimeExecutionMode, RuntimeTarget
from tributo.runtime_providers import open_job_submission_client
from tributo.util.annotations import PublicAPI

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 180
InferenceJobStatus = Literal["pending", "running", "succeeded", "failed", "cancelled"]
TerminalInferenceJobStatus = Literal["succeeded", "failed", "cancelled"]
_TERMINAL_RAY_STATUSES = frozenset({"SUCCEEDED", "FAILED", "STOPPED"})
_MAX_RESOLVED_PLAN_B64_BYTES = 64 * 1024
_REQUEST_ENV = "TRIBUTO_INFERENCE_REQUEST_B64"
_RESERVED_ENV_KEYS = frozenset(
    {
        "TRIBUTO_RUN_ID",
        "TRIBUTO_ATTEMPT_ID",
        "TRIBUTO_SUBMISSION_ID",
        "TRIBUTO_PARENT_RUN_ID",
        "TRIBUTO_JOB_KIND",
        "TRIBUTO_INFERENCE_PLAN_B64",
        _REQUEST_ENV,
    }
)


class _InferenceWaitTimeoutError(TimeoutError):
    """The polling deadline expired without observing a terminal job state."""


@PublicAPI(stability="alpha")
class InferenceJobAttempt(BaseModel):
    """Immutable record of one Ray Jobs inference attempt."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        hide_input_in_errors=True,
    )

    run_id: str = Field(min_length=1)
    attempt_id: str = Field(min_length=1)
    submission_id: str = Field(min_length=1)
    ray_job_id: str | None = Field(default=None, min_length=1)
    attempt_number: int = Field(ge=1)
    status: InferenceJobStatus
    retryable: bool = False


@PublicAPI(stability="alpha")
class InferenceJobResult(BaseModel):
    """Terminal Ray Jobs state with all inference attempts."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        hide_input_in_errors=True,
    )

    run_id: str = Field(min_length=1)
    submission_id: str = Field(min_length=1)
    ray_job_id: str | None = Field(default=None, min_length=1)
    status: TerminalInferenceJobStatus
    logs: str = ""
    attempts: tuple[InferenceJobAttempt, ...] = ()
    retryable: bool = False


@PublicAPI(stability="alpha")
def map_ray_job_status(status: JobStatus | str) -> InferenceJobStatus:
    """Translate Ray Jobs state without inventing a ``partial`` terminal."""
    status_name = _ray_status_name(status)
    mapping: dict[str, InferenceJobStatus] = {
        "PENDING": "pending",
        "RUNNING": "running",
        "SUCCEEDED": "succeeded",
        "FAILED": "failed",
        "STOPPED": "cancelled",
    }
    return mapping[status_name]


def _job_options(ray_options: dict[str, Any] | None) -> dict[str, Any]:
    jobs = scopes(freeze_options({} if ray_options is None else ray_options), "jobs")[
        "jobs"
    ]
    return scopes(jobs, "client", "submit_job")


@PublicAPI(stability="alpha")
def submit_inference_request(
    request: InferenceRequest,
    *,
    dashboard_url: str = DEFAULT_DASHBOARD_URL,
    ray_options: dict[str, Any] | None = None,
    runtime_target: RuntimeTarget | None = None,
    env_vars: dict[str, str] | None = None,
    project_root: Path | None = None,
    resolver: InferenceResolver | None = None,
) -> str:
    """Resolve once and return the accepted Ray Jobs submission identity."""
    return submit_inference_request_with_identity(
        request,
        dashboard_url=dashboard_url,
        ray_options=ray_options,
        runtime_target=runtime_target,
        env_vars=env_vars,
        project_root=project_root,
        resolver=resolver,
    ).submission_id


@PublicAPI(stability="alpha")
def submit_inference_request_with_identity(
    request: InferenceRequest,
    *,
    dashboard_url: str = DEFAULT_DASHBOARD_URL,
    ray_options: dict[str, Any] | None = None,
    runtime_target: RuntimeTarget | None = None,
    env_vars: dict[str, str] | None = None,
    project_root: Path | None = None,
    resolver: InferenceResolver | None = None,
) -> RayJobSubmission:
    """Resolve once, freeze the plan, and return complete submission identity."""
    if runtime_target is not None:
        if runtime_target.execution_mode is RuntimeExecutionMode.LOCAL:
            raise JobConfigurationError(
                "local runtime targets require submit_inference_request_with_retry"
            )
        if runtime_target.is_managed:
            raise JobConfigurationError(
                "managed runtime targets require submit_inference_request_with_retry"
            )
        dashboard_url = runtime_target.require_jobs_address()
    _validate_env_vars(env_vars)
    jobs = _job_options(ray_options)
    deferred = _deferred_request(request, resolver)
    if deferred is not None:
        return _submit_deferred_request(
            _get_submission_client(dashboard_url, jobs["client"]),
            deferred,
            attempt_id="attempt-1",
            submit_options=jobs["submit_job"],
            env_vars=env_vars,
            project_root=project_root,
        )
    plan = (resolver or InferenceResolver()).resolve(request)
    client = _get_submission_client(dashboard_url, jobs["client"])
    return _submit_resolved_plan(
        client,
        plan=plan,
        submit_options=jobs["submit_job"],
        env_vars=env_vars,
        project_root=project_root,
    )


@PublicAPI(stability="alpha")
def submit_resolved_inference(
    plan: ResolvedInference,
    *,
    dashboard_url: str = DEFAULT_DASHBOARD_URL,
    ray_options: dict[str, Any] | None = None,
    runtime_target: RuntimeTarget | None = None,
    env_vars: dict[str, str] | None = None,
    project_root: Path | None = None,
) -> str:
    """Submit an already-frozen plan and return its submission identity."""
    return submit_resolved_inference_with_identity(
        plan,
        dashboard_url=dashboard_url,
        ray_options=ray_options,
        runtime_target=runtime_target,
        env_vars=env_vars,
        project_root=project_root,
    ).submission_id


@PublicAPI(stability="alpha")
def submit_resolved_inference_with_identity(
    plan: ResolvedInference,
    *,
    dashboard_url: str = DEFAULT_DASHBOARD_URL,
    ray_options: dict[str, Any] | None = None,
    runtime_target: RuntimeTarget | None = None,
    env_vars: dict[str, str] | None = None,
    project_root: Path | None = None,
) -> RayJobSubmission:
    """Submit a frozen plan and return workload-neutral Ray Jobs identity."""
    if runtime_target is not None:
        if runtime_target.execution_mode is RuntimeExecutionMode.LOCAL:
            raise JobConfigurationError(
                "local runtime targets require submit_inference_request_with_retry"
            )
        if runtime_target.is_managed:
            raise JobConfigurationError(
                "managed runtime targets require submit_inference_request_with_retry"
            )
        dashboard_url = runtime_target.require_jobs_address()
    _validate_env_vars(env_vars)
    jobs = _job_options(ray_options)
    client = _get_submission_client(dashboard_url, jobs["client"])
    return _submit_resolved_plan(
        client,
        plan=plan,
        submit_options=jobs["submit_job"],
        env_vars=env_vars,
        project_root=project_root,
    )


@PublicAPI(stability="alpha")
def submit_inference_request_with_retry(
    request: InferenceRequest,
    *,
    dashboard_url: str = DEFAULT_DASHBOARD_URL,
    ray_options: dict[str, Any] | None = None,
    runtime_target: RuntimeTarget | None = None,
    env_vars: dict[str, str] | None = None,
    project_root: Path | None = None,
    resolver: InferenceResolver | None = None,
    max_attempts: int = 1,
    timeout: int = DEFAULT_TIMEOUT,
    poll_interval: int = 2,
    retry_classifier: Callable[[JobStatus | str, str], bool] | None = None,
) -> InferenceJobResult:
    """Submit stable attempts; STOPPED maps to cancelled and is never retried."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    _validate_env_vars(env_vars)
    jobs = _job_options(ray_options)
    deferred = _deferred_request(request, resolver)
    if runtime_target is not None:
        if (
            runtime_target.execution_mode is RuntimeExecutionMode.LOCAL
            or runtime_target.is_managed
        ):
            with open_job_submission_client(
                runtime_target,
                **({"ray_options": jobs["client"]} if jobs["client"] else {}),
            ) as client:
                return submit_inference_request_with_retry(
                    request,
                    dashboard_url=client.get_address(),
                    ray_options=ray_options,
                    runtime_target=None,
                    env_vars=env_vars,
                    project_root=project_root,
                    resolver=resolver,
                    max_attempts=max_attempts,
                    timeout=timeout,
                    poll_interval=poll_interval,
                    retry_classifier=retry_classifier,
                )
        dashboard_url = runtime_target.require_jobs_address()
    if (
        deferred is not None
        and max_attempts > 1
        and not (
            isinstance(deferred.model, BundleModelReference)
            and deferred.model.expected_manifest_sha256 is not None
        )
    ):
        raise JobConfigurationError(
            "Detached CPU I/O retries require a pinned Bundle manifest digest"
        )
    first_plan = (
        (resolver or InferenceResolver()).resolve(request) if deferred is None else None
    )
    client = _get_submission_client(dashboard_url, jobs["client"])
    attempts: list[InferenceJobAttempt] = []
    last: dict[str, Any] | None = None

    for attempt_number in range(1, max_attempts + 1):
        if deferred is not None:
            submission = _submit_deferred_request(
                client,
                deferred,
                attempt_id=f"attempt-{attempt_number}",
                submit_options=jobs["submit_job"],
                env_vars=env_vars,
                project_root=project_root,
            )
        else:
            assert first_plan is not None
            submission = _submit_resolved_plan(
                client,
                plan=_plan_for_attempt(first_plan, attempt_number),
                submit_options=jobs["submit_job"],
                env_vars=env_vars,
                project_root=project_root,
            )
        last = wait_for_job(
            client,
            submission.submission_id,
            timeout=timeout,
            poll_interval=poll_interval,
        )
        ray_status = last["status"]
        status = map_ray_job_status(ray_status)
        logs = str(last.get("logs", ""))
        retryable = bool(
            status == "failed"
            and retry_classifier is not None
            and retry_classifier(ray_status, logs)
        )
        attempts.append(
            InferenceJobAttempt(
                run_id=submission.run_id,
                attempt_id=submission.attempt_id,
                submission_id=submission.submission_id,
                ray_job_id=submission.ray_job_id,
                attempt_number=attempt_number,
                status=status,
                retryable=retryable,
            )
        )
        if status == "succeeded" or not retryable:
            break

    if last is None:
        raise RuntimeError("inference job did not produce a terminal result")
    final_status = cast(TerminalInferenceJobStatus, attempts[-1].status)
    return InferenceJobResult(
        run_id=attempts[0].run_id,
        submission_id=attempts[-1].submission_id,
        ray_job_id=attempts[-1].ray_job_id,
        status=final_status,
        logs=str(last.get("logs", "")),
        attempts=tuple(attempts),
        retryable=attempts[-1].retryable,
    )


def _deferred_request(
    request: InferenceRequest, resolver: InferenceResolver | None
) -> InferenceRequest | None:
    if request.execution.cpu_io is None or ray.is_initialized():
        return None
    if resolver is not None:
        raise JobConfigurationError(
            "Detached CPU I/O does not support a custom inference resolver"
        )
    return InferenceRequest.model_validate(request.model_dump(mode="python"))


def _submit_deferred_request(
    client: JobSubmissionClient,
    request: InferenceRequest,
    *,
    attempt_id: str,
    env_vars: dict[str, str] | None,
    project_root: Path | None,
    submit_options: dict[str, Any],
) -> RayJobSubmission:
    cpu_io = request.execution.cpu_io
    assert cpu_io is not None
    payload = json.dumps(
        request.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    encoded = base64.urlsafe_b64encode(payload).decode("ascii")
    if len(encoded) > _MAX_RESOLVED_PLAN_B64_BYTES:
        raise ValueError(
            "Inference request exceeds the 65536-byte Ray Jobs transport limit"
        )
    request_digest = hashlib.sha256(payload).hexdigest()
    run_identity = request_digest
    if (
        request.run_id is None
        and isinstance(request.model, BundleModelReference)
        and request.model.expected_manifest_sha256 is None
    ):
        # The CPU job can resolve the same alias to a different Bundle each time.
        run_identity = uuid4().hex
    run_id = request.run_id or generate_submission_id(
        "infer-run", run_identity, request.parent_run_id or ""
    )
    submission_id = generate_submission_id("infer", run_id, attempt_id)
    job_env = dict(env_vars or {})
    job_env.update(
        {
            "TRIBUTO_RUN_ID": run_id,
            "TRIBUTO_ATTEMPT_ID": attempt_id,
            "TRIBUTO_SUBMISSION_ID": submission_id,
            "TRIBUTO_JOB_KIND": "inference",
            _REQUEST_ENV: encoded,
        }
    )
    if request.parent_run_id is not None:
        job_env["TRIBUTO_PARENT_RUN_ID"] = request.parent_run_id
    return _submit_attempt(
        client,
        ray_options=submit_options,
        entrypoint=f"python -m tributo.inference.batch_job --request-env {_REQUEST_ENV}",
        runtime_env=build_runtime_env(project_root=project_root, env_vars=job_env),
        run_id=run_id,
        attempt_id=attempt_id,
        submission_id=submission_id,
        request_digest=request_digest,
        entrypoint_label_selector=dict(cpu_io.label_selector),
    )


def _submit_resolved_plan(
    client: JobSubmissionClient,
    *,
    plan: ResolvedInference,
    env_vars: dict[str, str] | None,
    project_root: Path | None,
    submit_options: dict[str, Any],
) -> RayJobSubmission:
    plan = ResolvedInference.model_validate(plan.model_dump(mode="python"))
    encoded_plan = base64.urlsafe_b64encode(
        plan.model_dump_json().encode("utf-8")
    ).decode("ascii")
    encoded_plan_size = len(encoded_plan.encode("ascii"))
    if encoded_plan_size > _MAX_RESOLVED_PLAN_B64_BYTES:
        raise ValueError(
            "Resolved inference plan exceeds the 65536-byte Ray Jobs "
            "environment transport limit"
        )
    job_env = dict(env_vars or {})
    job_env.update(
        {
            "TRIBUTO_RUN_ID": plan.run_id,
            "TRIBUTO_ATTEMPT_ID": plan.attempt_id,
            "TRIBUTO_SUBMISSION_ID": plan.submission_id,
            "TRIBUTO_JOB_KIND": "inference",
            "TRIBUTO_INFERENCE_PLAN_B64": encoded_plan,
        }
    )
    if plan.parent_run_id is not None:
        job_env["TRIBUTO_PARENT_RUN_ID"] = plan.parent_run_id
    runtime_env = build_runtime_env(
        project_root=project_root,
        env_vars=job_env,
    )
    submission = _submit_attempt(
        client,
        ray_options=submit_options,
        entrypoint=(
            "python -m tributo.inference.batch_job "
            "--resolved-plan-env TRIBUTO_INFERENCE_PLAN_B64"
        ),
        runtime_env=runtime_env,
        run_id=plan.run_id,
        attempt_id=plan.attempt_id,
        submission_id=plan.submission_id,
        request_digest=plan.plan_digest,
        entrypoint_label_selector=(
            dict(plan.execution.cpu_io.label_selector)
            if plan.execution.cpu_io
            else None
        ),
    )
    logger.info(
        "Submitted inference attempt %s for run %s as submission %s",
        plan.attempt_id,
        plan.run_id,
        submission.submission_id,
    )
    return submission


def _submit_attempt(
    client: JobSubmissionClient,
    *,
    ray_options: dict[str, Any],
    entrypoint: str,
    runtime_env: dict[str, Any],
    run_id: str,
    attempt_id: str,
    submission_id: str,
    request_digest: str | None = None,
    entrypoint_label_selector: dict[str, str] | None = None,
) -> RayJobSubmission:
    return _submit_ray_job_with_client(
        client,
        entrypoint=entrypoint,
        ray_options=ray_options,
        runtime_env=runtime_env,
        run_id=run_id,
        attempt_id=attempt_id,
        submission_id=submission_id,
        request_digest=request_digest,
        entrypoint_label_selector=entrypoint_label_selector,
    )


def _plan_for_attempt(
    first_plan: ResolvedInference, attempt_number: int
) -> ResolvedInference:
    attempt_id = f"attempt-{attempt_number}"
    submission_id = generate_submission_id("infer", first_plan.run_id, attempt_id)
    return first_plan.model_copy(
        update={"attempt_id": attempt_id, "submission_id": submission_id}
    )


def _validate_env_vars(env_vars: dict[str, str] | None) -> None:
    if env_vars is None:
        return
    conflicts = _RESERVED_ENV_KEYS.intersection(env_vars)
    if conflicts:
        raise ValueError(
            "env_vars must not contain reserved inference keys: "
            + ", ".join(sorted(conflicts))
        )


def _ray_status_name(status: JobStatus | str) -> str:
    status_name = str(getattr(status, "value", status)).upper()
    if status_name not in {"PENDING", "RUNNING", "SUCCEEDED", "FAILED", "STOPPED"}:
        raise ValueError(f"Unsupported Ray job status: {status_name!r}")
    return status_name


@PublicAPI(stability="alpha")
def wait_for_job(
    client: JobSubmissionClient,
    job_id: str,
    *,
    timeout: int = DEFAULT_TIMEOUT,
    poll_interval: int = 2,
) -> dict[str, Any]:
    """Wait for one Ray job terminal state and retain its logs."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get_job_status(job_id)
        if _ray_status_name(status) in _TERMINAL_RAY_STATUSES:
            return {"status": status, "logs": _get_job_logs(client, job_id)}
        time.sleep(poll_interval)
    status = client.get_job_status(job_id)
    if _ray_status_name(status) in _TERMINAL_RAY_STATUSES:
        return {"status": status, "logs": _get_job_logs(client, job_id)}
    raise _InferenceWaitTimeoutError(f"Job {job_id} did not complete within {timeout}s")


def _get_job_logs(client: JobSubmissionClient, job_id: str) -> str:
    try:
        return client.get_job_logs(job_id)
    except Exception as exc:
        logger.warning(
            "Could not retrieve logs for terminal inference job %s (%s)",
            job_id,
            type(exc).__name__,
        )
        return ""


@retry_with_exponential_backoff(
    max_retries=3,
    base_delay=1.0,
    exceptions=(ConnectionError, TimeoutError, OSError),
)
def _get_submission_client(
    dashboard_url: str, options: dict[str, Any]
) -> JobSubmissionClient:
    """Create the Ray client; retries stop before the submission boundary."""
    return JobSubmissionClient(
        dashboard_url,
        **native_options(
            "jobs.client", options, owned=("address", "headers", "cookies", "metadata")
        ),
    )


__all__ = [
    "InferenceJobAttempt",
    "InferenceJobResult",
    "map_ray_job_status",
    "submit_inference_request",
    "submit_inference_request_with_identity",
    "submit_inference_request_with_retry",
    "submit_resolved_inference",
    "submit_resolved_inference_with_identity",
    "wait_for_job",
]
