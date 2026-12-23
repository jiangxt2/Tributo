"""Reconcile durable training attempts and their SDK results against Ray Jobs."""

import logging
import time
from collections.abc import Mapping
from datetime import timedelta
from typing import Any

from ray.dashboard.modules.job.pydantic_models import JobDetails

from tributo.ray_jobs import _submit_ray_job_with_client

from .platform_probe import _WORKER_PACKAGE, ProbeClient, ProbeRequest, probe
from .run_store import RunStore
from .tributo_platform_worker.contracts import Deployment
from .tributo_platform_worker.training import (
    RECEIPT_PREFIX,
    REQUEST_ENV,
    TrainingExecution,
    TrainingReceipt,
)

_LEASE = timedelta(minutes=3)
_POLL = timedelta(seconds=3)
_RESULT_WINDOW = 120
_MAX_RECEIPT = 1 << 20
_LOG = logging.getLogger(__name__)


def owns_job(
    client: ProbeClient, execution: TrainingExecution, info: JobDetails
) -> bool:
    metadata = info.metadata or {}
    return (
        client.cluster_id() == execution.cluster_id
        and info.submission_id == execution.submission_id
        and metadata.get("tributo.run_id") == str(execution.run_id)
        and metadata.get("tributo.attempt_id") == str(execution.attempt_id)
        and metadata.get("tributo.request_digest") == execution.request_digest
    )


def _receipt(
    client: ProbeClient, execution: TrainingExecution
) -> TrainingReceipt | None:
    lines = client.get_job_logs(execution.submission_id).splitlines()
    raw = next(
        (
            line[len(RECEIPT_PREFIX) :]
            for line in reversed(lines)
            if line.startswith(RECEIPT_PREFIX)
        ),
        None,
    )
    if raw is None:
        return None
    if len(raw.encode()) > _MAX_RECEIPT:
        raise ValueError("The training receipt is too large.")
    receipt = TrainingReceipt.model_validate_json(raw)
    if (
        receipt.run_id,
        receipt.attempt_id,
        receipt.submission_id,
        receipt.request_digest,
    ) != (
        execution.run_id,
        execution.attempt_id,
        execution.submission_id,
        execution.request_digest,
    ):
        raise ValueError("The training receipt does not belong to this Attempt.")
    return receipt


def _verify_delivery(receipt: TrainingReceipt) -> None:
    if (
        receipt.status != "succeeded"
        or receipt.bundle is None
        or receipt.execution_receipt is None
        or receipt.execution_id is None
        or receipt.plan_id is None
    ):
        raise ValueError("The training receipt is incomplete.")
    if (
        receipt.execution_receipt.get("run_id") != receipt.execution_id
        or receipt.execution_receipt.get("plan_id") != receipt.plan_id
    ):
        raise ValueError(
            "The SDK execution evidence does not match the training receipt."
        )


class TrainingController:
    def __init__(self, store: RunStore, deployment: Deployment) -> None:
        self.store = store
        self.deployment = deployment

    def run(self) -> None:
        while True:
            try:
                if self.check_one():
                    continue
            except Exception:
                _LOG.warning("The training Controller could not complete a check.")
            time.sleep(1)

    def check_one(self) -> bool:
        claim = self.store.claim(_LEASE)
        if claim is None:
            return False
        state = claim["state"]
        try:
            execution = TrainingExecution.model_validate(claim["execution"])
        except ValueError:
            self.store.complete_check(
                claim,
                "failed" if state == "pending_submission" else state,
                delay=_POLL,
                diagnostic="Invalid stored training request. Review required.",
            )
            return True
        target = self.deployment.clusters.get(execution.profile.target)
        if (
            target is None
            or self.deployment.project != execution.project
            or (target.instance, target.environment)
            != (
                execution.profile.instance,
                execution.profile.environment,
            )
        ):
            self.store.complete_check(
                claim,
                "failed" if state == "pending_submission" else state,
                delay=_POLL,
                diagnostic="The pinned Ray environment is no longer authorized.",
            )
            return True
        try:
            client = ProbeClient(target.dashboard)
            if client.cluster_id() != execution.cluster_id:
                self.store.complete_check(
                    claim,
                    "failed" if state == "pending_submission" else state,
                    delay=_POLL,
                    diagnostic="The pinned Ray cluster instance changed.",
                )
                return True
            if state == "pending_submission":
                if not self._preflight(execution, target.dashboard):
                    self.store.complete_check(
                        claim,
                        "failed",
                        diagnostic="The selected resources, algorithm, or dataset are unavailable on Ray.",
                    )
                    return True
                if client.cluster_id() != execution.cluster_id:
                    self.store.complete_check(
                        claim,
                        "failed",
                        diagnostic="The pinned Ray cluster instance changed.",
                    )
                    return True
                if not self.store.mark_submitting(claim):
                    return True
                state = "submitting"
                if self.store.holds_claim(claim):
                    self._submit(client, execution)
            self._observe(client, claim, execution)
        except Exception:
            self.store.complete_check(
                claim,
                state,
                delay=_POLL,
                diagnostic="Ray job ownership or status could not be confirmed. Verification pending.",
            )
        return True

    @staticmethod
    def _preflight(execution: TrainingExecution, dashboard: str) -> bool:
        for bound in execution.inputs.values():
            evidence = probe(
                dashboard,
                ProbeRequest(
                    project=execution.project,
                    instance=execution.profile.instance,
                    environment=execution.profile.environment,
                    source=bound.source,
                    dataset=bound.dataset,
                    algorithm=execution.algorithm,
                ),
            )
            slots = sum(
                int(cpus / execution.cpus_per_worker) for cpus in evidence.worker_cpus
            )
            if (
                not evidence.read
                or evidence.algorithm_dependency != "verified"
                or slots < execution.workers
            ):
                return False
        return True

    @staticmethod
    def _submit(client: ProbeClient, execution: TrainingExecution) -> None:
        _submit_ray_job_with_client(
            client,
            entrypoint="python -m tributo_platform_worker.training",
            run_id=str(execution.run_id),
            attempt_id=str(execution.attempt_id),
            submission_id=execution.submission_id,
            runtime_env={
                "py_modules": [str(_WORKER_PACKAGE)],
                "excludes": ["__pycache__"],
                "env_vars": {REQUEST_ENV: execution.model_dump_json()},
            },
            metadata={
                "tributo.run_id": str(execution.run_id),
                "tributo.attempt_id": str(execution.attempt_id),
            },
            request_digest=execution.request_digest,
        )

    def _observe(
        self,
        client: ProbeClient,
        claim: Mapping[str, Any],
        execution: TrainingExecution,
    ) -> None:
        info = client.get_job_info(execution.submission_id)
        if not owns_job(client, execution, info):
            self.store.complete_check(
                claim,
                claim["state"]
                if claim["state"] != "pending_submission"
                else "submitting",
                delay=_POLL,
                diagnostic="The Ray job identity differs from the pinned Attempt. Review required.",
            )
            return
        status = info.status.value
        observation = {"ray_job_id": info.job_id}
        if status in ("PENDING", "RUNNING"):
            if claim["cancel_requested_at"] is not None and self.store.holds_claim(
                claim
            ):
                client.stop_job(execution.submission_id)
            self.store.complete_check(
                claim,
                "queued" if status == "PENDING" else "running",
                delay=_POLL,
                **observation,
            )
        elif status == "STOPPED":
            self.store.complete_check(claim, "cancelled", **observation)
        elif status == "FAILED":
            diagnostic = "Ray reported a training failure."
            try:
                failure = _receipt(client, execution)
            except Exception:
                pass
            else:
                if (
                    failure is not None
                    and failure.status == "failed"
                    and failure.diagnostic is not None
                ):
                    diagnostic = failure.diagnostic
            self.store.complete_check(
                claim,
                "failed",
                diagnostic=diagnostic,
                **observation,
            )
        elif status == "SUCCEEDED":
            self._deliver(client, claim, execution, info.end_time, info.job_id)
        else:
            raise ValueError("Unsupported Ray job status.")

    def _deliver(
        self,
        client: ProbeClient,
        claim: Mapping[str, Any],
        execution: TrainingExecution,
        end_time: int | None,
        ray_job_id: str | None,
    ) -> None:
        try:
            receipt = _receipt(client, execution)
            if receipt is not None:
                _verify_delivery(receipt)
        except ValueError:
            self.store.complete_check(
                claim,
                "result_unconfirmed",
                ray_job_id=ray_job_id,
                diagnostic="Ray completed the job. The SDK result did not pass verification.",
            )
            return
        except Exception:
            receipt = None
        if receipt is None:
            expired = (
                end_time is None or time.time() - end_time / 1000 >= _RESULT_WINDOW
            )
            self.store.complete_check(
                claim,
                "result_unconfirmed" if expired else "confirming",
                delay=_POLL,
                ray_job_id=ray_job_id,
                diagnostic="Ray completed the job. The SDK result is unavailable.",
            )
        else:
            self.store.complete_check(
                claim,
                "succeeded",
                ray_job_id=ray_job_id,
                receipt=receipt.model_dump(mode="json"),
            )
