"""Submit the platform's trusted probe through the Ray Jobs SDK."""

import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit
from uuid import uuid4

from ray.job_submission import JobSubmissionClient
from requests import Response

from .tributo_platform_worker.__main__ import _RECEIPT, ProbeEvidence, ProbeRequest
from .tributo_platform_worker.contracts import Deployment, PlatformError

_TIMEOUT = 30
_WORKER_PACKAGE = Path(__file__).with_name("tributo_platform_worker")


class RayJobNotFound(RuntimeError):
    """The Ray Jobs endpoint explicitly reported a missing submission."""


class ProbeClient(JobSubmissionClient):
    """Use Ray's client with an HTTP deadline on each API call."""

    def _do_request(self, method: str, endpoint: str, **kwargs: Any) -> Response:
        kwargs.setdefault("timeout", (3, 5))
        response = cast(Response, super()._do_request(method, endpoint, **kwargs))
        submission = endpoint.removeprefix("/api/jobs/")
        if (
            method == "GET"
            and endpoint.startswith("/api/jobs/")
            and submission
            and "/" not in submission
            and response.status_code == 404
            and response.text.strip() == f"Job {submission} does not exist"
        ):
            raise RayJobNotFound("Ray does not have a record for this submission.")
        return response

    def cluster_id(self) -> str:
        response = self._do_request("GET", "/cluster_id")
        response.raise_for_status()
        value = response.json()["data"]["clusterId"]
        if not isinstance(value, str) or not value:
            raise ValueError("Ray did not report a cluster identity.")
        return value


def local_result_cluster(deployment: Deployment) -> str:
    """A fresh local cluster cannot recover a job from a stopped launcher."""
    dashboard = deployment.clusters["local"].dashboard
    if urlsplit(dashboard).port == 0:
        raise PlatformError(
            "The original local runtime stopped. Its result cannot be rechecked."
        )
    try:
        return ProbeClient(dashboard).cluster_id()
    except Exception:
        raise PlatformError("The local Ray cluster is unavailable.", 503) from None


def probe(dashboard: str, payload: ProbeRequest) -> ProbeEvidence:
    fallback = ProbeEvidence(
        observed_at=datetime.now(UTC), reason="Runtime evidence is unavailable."
    )
    job_id = f"tributo-platform-probe-{uuid4()}"
    deadline = time.monotonic() + _TIMEOUT
    client: ProbeClient | None = None
    terminal = False
    try:
        # The entrypoint is fixed, and the runtime environment contains only
        # deployment references and the user's structured dataset selection.
        client = ProbeClient(dashboard)
        client.submit_job(
            entrypoint="python -m tributo_platform_worker",
            submission_id=job_id,
            runtime_env={
                "py_modules": [str(_WORKER_PACKAGE)],
                "excludes": ["__pycache__"],
                "env_vars": {
                    "TRIBUTO_PLATFORM_PROBE_REQUEST": payload.model_dump_json()
                },
            },
        )
        while time.monotonic() < deadline:
            status = client.get_job_status(job_id)
            if status.is_terminal():
                terminal = True
                if status.value != "SUCCEEDED":
                    return fallback
                for line in reversed(client.get_job_logs(job_id).splitlines()):
                    if line.startswith(_RECEIPT):
                        return ProbeEvidence.model_validate_json(line[len(_RECEIPT) :])
                return fallback
            time.sleep(0.5)
    except Exception:
        return fallback
    finally:
        if client is not None and not terminal:
            # A failed submission response can still leave this job running.
            with suppress(Exception):
                client.stop_job(job_id)
    return fallback.model_copy(update={"reason": "Runtime probe timed out."})
