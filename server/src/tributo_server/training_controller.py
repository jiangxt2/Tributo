"""Reconcile durable training attempts and their SDK results against Ray Jobs."""

import logging
import re
import time
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from math import isfinite, prod
from typing import Any

from ray.dashboard.modules.job.pydantic_models import JobDetails

from tributo._common.runtime_env import build_runtime_env
from tributo.ray_jobs import _submit_ray_job_with_client

from .monitoring import snapshot
from .platform_probe import (
    _WORKER_PACKAGE,
    ProbeClient,
    ProbeRequest,
    RayJobNotFound,
    probe,
)
from .run_store import RunStore
from .tributo_platform_worker import prediction
from .tributo_platform_worker.contracts import Deployment
from .tributo_platform_worker.training import (
    RECEIPT_PREFIX,
    REQUEST_ENV,
    Search,
    TrainingExecution,
    TrainingReceipt,
)

_LEASE = timedelta(minutes=3)
_POLL = timedelta(seconds=3)
_MAX_RECEIPT = 1 << 20
_LOG = logging.getLogger(__name__)
Execution = TrainingExecution | prediction.PredictionExecution


def _result_expired(deadline: datetime | None) -> bool:
    return deadline is not None and datetime.now(UTC) >= deadline


def owns_job(client: ProbeClient, execution: Execution, info: JobDetails) -> bool:
    metadata = info.metadata or {}
    return (
        client.cluster_id() == execution.cluster_id
        and info.submission_id == execution.submission_id
        and metadata.get("tributo.run_id") == str(execution.run_id)
        and metadata.get("tributo.attempt_id") == str(execution.attempt_id)
        and metadata.get("tributo.request_digest") == execution.request_digest
    )


def _receipt(
    client: ProbeClient, execution: Execution
) -> TrainingReceipt | prediction.PredictionReceipt | None:
    if isinstance(execution, prediction.PredictionExecution):
        return prediction.read_prediction(execution)
    lines = client.get_job_logs(execution.submission_id).splitlines()
    raw = next(
        (
            line[len(RECEIPT_PREFIX) :]
            for raw_line in reversed(lines)
            # Ray Data may restore the progress cursor on the same line as the receipt.
            if RECEIPT_PREFIX in raw_line
            and (line := re.sub(r"^(?:\x1b\[[0-9]*A)+", "", raw_line)).startswith(
                RECEIPT_PREFIX
            )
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


def _verify_search(search: Search, summary: dict | None) -> None:
    """Accept only a finite winning score from this attempt's resolved grid."""
    if (
        not summary
        or not search.metric
        or search.mode not in {"min", "max"}
        or summary.get("metric") != search.metric
        or summary.get("mode") != search.mode
    ):
        raise ValueError("Search objective mismatch.")
    trials = summary.get("trials")
    if not isinstance(trials, list) or len(trials) > prod(
        map(len, search.grid.values())
    ):
        raise ValueError("Invalid trial count.")

    def valid_score(value):
        return type(value) in (int, float) and isfinite(value)

    eligible = []
    for trial in trials:
        if not isinstance(trial, dict):
            raise ValueError("Malformed trial.")
        if trial.get("status") == "ineligible" and trial.get("score") is None:
            continue
        params = trial.get("parameters")
        if (
            trial.get("status") != "completed"
            or not valid_score(trial.get("score"))
            or not isinstance(params, dict)
            or params.keys() != search.grid.keys()
            or any(
                not valid_score(v) or v not in search.grid[k] for k, v in params.items()
            )
        ):
            raise ValueError("Invalid completed trial.")
        eligible.append(trial)
    if not eligible or not valid_score(summary.get("objective_value")):
        raise ValueError("No eligible trial.")
    best = (min if search.mode == "min" else max)(eligible, key=lambda t: t["score"])
    if (
        best["parameters"] != summary.get("parameters")
        or best["score"] != summary["objective_value"]
    ):
        raise ValueError("Trial selection mismatch.")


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


def _verification_guard(store, claim, stopping=None):
    """Renew during I/O. The receipt lookup window is separate from this bounded scan."""
    started = next_check = time.monotonic()

    def check():
        nonlocal next_check
        if stopping is not None and stopping.is_set():
            raise InterruptedError("Controller is stopping.")
        now = time.monotonic()
        if now - started >= 1800:
            raise TimeoutError("Prediction verification took too long.")
        if now >= next_check:
            if not store.renew_confirmation(claim, _LEASE):
                raise TimeoutError("Lost the prediction verification lease.")
            next_check = now + _LEASE.total_seconds() / 3

    return check


class TrainingController:
    def __init__(self, store: RunStore, deployment: Deployment) -> None:
        from threading import Event

        self.store = store
        self.deployment = deployment
        self._verifier = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="prediction-check"
        )
        self._active: Future[None] | None = None
        self._stopping = Event()

    def close(self) -> None:
        self._stopping.set()
        self._verifier.shutdown(wait=True)

    def run(self, stop=None) -> None:
        if stop is not None:
            self._stopping = stop
        try:
            while not self._stopping.is_set():
                try:
                    if self.check_one():
                        continue
                except Exception:
                    _LOG.warning("The training Controller could not complete a check.")
                self._stopping.wait(1)
        finally:
            self.close()

    def _defer_verification(
        self, claim: Mapping[str, Any], *, ray_job_id: str | None = None
    ) -> bool:
        if self._active is None or self._active.done():
            return False
        self.store.complete_check(
            claim,
            "confirming",
            delay=_POLL,
            ray_job_id=ray_job_id,
            waiting_for_verifier=True,
        )
        return True

    def check_one(self) -> bool:
        claim = self.store.claim(_LEASE)
        if claim is None:
            return False
        state = claim["state"]
        try:
            payload = claim["execution"]
            contract = (
                prediction.PredictionExecution
                if payload.get("kind") == "prediction"
                else TrainingExecution
            )
            execution = contract.model_validate(payload)
        except ValueError:
            self.store.complete_check(
                claim,
                self._unavailable_state(claim, state, reject_pending=True),
                delay=_POLL,
                diagnostic="Invalid stored run request. Review required.",
            )
            return True
        if state == "confirming" and isinstance(
            execution, prediction.PredictionExecution
        ):
            if self._defer_verification(claim):
                return True
            claim = self.store.resume_confirmation(claim)
            if claim is None:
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
                self._unavailable_state(claim, state, reject_pending=True),
                delay=_POLL,
                diagnostic="The pinned Ray environment is no longer authorized.",
            )
            return True
        try:
            client = ProbeClient(target.dashboard)
            if client.cluster_id() != execution.cluster_id:
                self.store.complete_check(
                    claim,
                    self._unavailable_state(claim, state, reject_pending=True),
                    delay=_POLL,
                    diagnostic="The pinned Ray cluster instance changed.",
                )
                return True
            if state == "pending_submission":
                if isinstance(execution, TrainingExecution) and not self._preflight(
                    execution, target.dashboard
                ):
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
                    self.store.mark_submission_confirmed(claim)
            self._observe(client, claim, execution)
        except RayJobNotFound:
            if (
                claim["state"] == "submitting"
                and not claim["submission_confirmed"]
                and claim["cancel_requested_at"] is None
                and target.retain_training_jobs
                and not (
                    isinstance(execution, prediction.PredictionExecution)
                    and execution.doris_output
                )
            ):
                self._recover_missing(client, claim, execution)
            else:
                self._unavailable(claim, state)
        except Exception:
            self._unavailable(claim, state)
        return True

    def _recover_missing(
        self,
        client: ProbeClient,
        claim: Mapping[str, Any],
        execution: Execution,
    ) -> None:
        try:
            if client.cluster_id() != execution.cluster_id:
                self._unavailable(claim, "submitting")
                return
            if self.store.reserve_recovery(claim) and self.store.holds_claim(claim):
                self._submit(client, execution)
                self.store.mark_submission_confirmed(claim)
                self._observe(client, claim, execution)
                return
        except Exception:
            pass
        self._unavailable(claim, "submitting")

    @staticmethod
    def _unavailable_state(
        claim: Mapping[str, Any], state: str, *, reject_pending: bool = False
    ) -> str:
        if state == "confirming" and _result_expired(claim.get("result_deadline")):
            return "result_unconfirmed"
        return "failed" if reject_pending and state == "pending_submission" else state

    def _unavailable(self, claim: Mapping[str, Any], state: str) -> None:
        next_state = self._unavailable_state(claim, state)
        diagnostic = (
            "Ray job ownership or status could not be confirmed. Verification pending."
        )
        if next_state == "result_unconfirmed":
            diagnostic = "Ray completed the job. The SDK result is unavailable."
        elif state == "submitting" and claim["execution"].get("doris_output"):
            diagnostic = prediction.DIRECT_WRITE_WARNING
        elif state == "submitting" and claim.get("cancel_requested_at") is not None:
            diagnostic = (
                "Waiting to confirm cancellation of the original Ray submission."
            )
        self.store.complete_check(
            claim,
            next_state,
            delay=_POLL,
            diagnostic=diagnostic,
        )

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
    def _submit(client: ProbeClient, execution: Execution) -> None:
        run_id = str(execution.run_id)
        attempt_id = str(execution.attempt_id)
        if isinstance(execution, prediction.PredictionExecution):
            entrypoint = "python -m tributo_platform_worker.prediction"
            runtime_env = build_runtime_env(
                extra_py_modules=[_WORKER_PACKAGE],
                env_vars={
                    "TRIBUTO_JOB_KIND": "inference",
                    "TRIBUTO_LOG_LEVEL": execution.log_level,
                    "TRIBUTO_RUN_ID": run_id,
                    "TRIBUTO_ATTEMPT_ID": attempt_id,
                    "TRIBUTO_SUBMISSION_ID": execution.submission_id,
                    prediction.REQUEST_ENV: execution.model_dump_json(),
                },
            )
        else:
            entrypoint = "python -m tributo_platform_worker.training"
            runtime_env = {
                "py_modules": [str(_WORKER_PACKAGE)],
                "excludes": ["__pycache__"],
                "env_vars": {
                    REQUEST_ENV: execution.model_dump_json(),
                    "TRIBUTO_LOG_LEVEL": execution.log_level,
                },
            }
        _submit_ray_job_with_client(
            client,
            entrypoint=entrypoint,
            run_id=run_id,
            attempt_id=attempt_id,
            submission_id=execution.submission_id,
            runtime_env=runtime_env,
            metadata={
                "tributo.run_id": run_id,
                "tributo.attempt_id": attempt_id,
            },
            request_digest=execution.request_digest,
        )

    def _observe(
        self,
        client: ProbeClient,
        claim: Mapping[str, Any],
        execution: Execution,
    ) -> None:
        info = client.get_job_info(execution.submission_id)
        if not owns_job(client, execution, info):
            self.store.complete_check(
                claim,
                self._unavailable_state(
                    claim,
                    claim["state"]
                    if claim["state"] != "pending_submission"
                    else "submitting",
                ),
                delay=_POLL,
                diagnostic="The Ray job identity differs from the pinned Attempt. Review required.",
            )
            return
        status = info.status.value
        if (
            status in ("PENDING", "RUNNING")
            and claim["cancel_requested_at"] is not None
            and self.store.holds_claim(claim)
        ):
            client.stop_job(execution.submission_id)
        self.store.mark_submission_confirmed(
            claim, snapshot(client, execution, claim, info)
        )
        observation = {"ray_job_id": info.job_id}
        if status in ("PENDING", "RUNNING"):
            self.store.complete_check(
                claim,
                "queued" if status == "PENDING" else "running",
                delay=_POLL,
                **observation,
            )
        elif status == "STOPPED":
            if (
                isinstance(execution, prediction.PredictionExecution)
                and execution.doris_output
            ):
                observation["diagnostic"] = prediction.DIRECT_WRITE_WARNING
            self.store.complete_check(claim, "cancelled", **observation)
        elif status == "FAILED":
            search_receipt = None
            diagnostic = (
                "Ray reported a training failure."
                if isinstance(execution, TrainingExecution)
                else prediction.DIRECT_WRITE_WARNING
                if execution.doris_output
                else "Ray reported a prediction failure."
            )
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
                    if isinstance(failure, TrainingReceipt) and failure.tuning:
                        if (
                            isinstance(execution, TrainingExecution)
                            and execution.search
                        ):
                            try:
                                _verify_search(execution.search, failure.tuning)
                            except ValueError:
                                pass
                            else:
                                search_receipt = failure.model_dump(mode="json")
                    if (
                        isinstance(failure, TrainingReceipt)
                        and failure.failure is not None
                    ):
                        diagnostic += f" {failure.failure.format()}"
                        if failure.failure.diagnostic_code == "file_not_found":
                            diagnostic += " Check that the configured files are visible to the Ray runtime."
            self.store.complete_check(
                claim,
                "failed",
                diagnostic=diagnostic,
                receipt=search_receipt,
                **observation,
            )
        elif status == "SUCCEEDED":
            is_prediction = isinstance(execution, prediction.PredictionExecution)
            if is_prediction and self._defer_verification(claim, **observation):
                return
            deadline = self.store.mark_confirming(claim)
            if deadline is None:
                return
            if is_prediction:
                self._active = self._verifier.submit(
                    self._deliver, client, claim, execution, deadline, info.job_id
                )
                self._active.add_done_callback(self._check_verification)
            else:
                self._deliver(client, claim, execution, deadline, info.job_id)
        else:
            raise ValueError("Unsupported Ray job status.")

    @staticmethod
    def _check_verification(result: Future[None]) -> None:
        if result.exception() is not None:
            # Storage errors are handled in _deliver. A failed database update
            # leaves the attempt eligible for recovery when the lease expires.
            _LOG.warning("Could not persist prediction verification.")

    def _deliver(
        self,
        client: ProbeClient,
        claim: Mapping[str, Any],
        execution: Execution,
        deadline: datetime,
        ray_job_id: str | None,
    ) -> None:
        try:
            if isinstance(execution, prediction.PredictionExecution):
                execution.check_storage(self.deployment)
            receipt = _receipt(client, execution)
            if isinstance(receipt, TrainingReceipt):
                search = (
                    execution.search
                    if isinstance(execution, TrainingExecution)
                    else None
                )
                if search:
                    _verify_search(search, receipt.tuning)
                if search and search.action == "search":
                    if receipt.status != "succeeded" or receipt.bundle:
                        raise ValueError(
                            "Standalone search returned an unexpected result."
                        )
                else:
                    _verify_delivery(receipt)
            elif isinstance(receipt, prediction.PredictionReceipt):
                if (
                    receipt.status != "succeeded"
                    or receipt.bundle_id != execution.bundle_id
                    or receipt.manifest_sha256 != execution.model_digest
                ):
                    raise ValueError(
                        "The prediction receipt does not match the pinned model."
                    )
                if _result_expired(deadline):
                    raise TimeoutError("Result confirmation expired.")
                check = _verification_guard(self.store, claim, self._stopping)
                check()
                if execution.doris_output:
                    execution.direct_result(receipt)
                else:
                    manifest = prediction.read_fragments(
                        execution.output, receipt, progress=check
                    )
                    if execution.destination and (
                        not receipt.delivery
                        or receipt.delivery.uri != execution.destination.uri
                        or receipt.delivery.kind != execution.destination.kind
                        or receipt.delivery.rows != manifest.rows
                    ):
                        raise ValueError("External delivery was not confirmed.")
                check()
        except (ValueError, FileNotFoundError):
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
            self.store.complete_check(
                claim,
                "result_unconfirmed" if _result_expired(deadline) else "confirming",
                delay=_POLL,
                ray_job_id=ray_job_id,
                diagnostic="Ray completed the job. The SDK result is unavailable.",
            )
        else:
            completed = self.store.complete_check(
                claim,
                "succeeded",
                ray_job_id=ray_job_id,
                receipt=receipt.model_dump(mode="json"),
            )
            if (
                completed
                and isinstance(execution, TrainingExecution)
                and execution.example
                and not execution.search
            ):
                from .model_api import ModelRegistration, register_model
                from .platform_store import PlatformStore

                try:
                    register_model(
                        PlatformStore(self.store.engine, self.store.project),
                        ModelRegistration(
                            run_id=execution.run_id, attempt_id=execution.attempt_id
                        ),
                    )
                except Exception:
                    # Keep the verified Bundle available for manual registration.
                    _LOG.exception(
                        "Example model registration failed for attempt %s",
                        execution.attempt_id,
                    )
