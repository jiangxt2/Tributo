"""Project-scoped run state and short-lived Controller claims."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from .attempt_events import append, entry, state_entry
from .platform_store import (
    JSON_DOCUMENT,
    PlatformStore,
    UTCDateTime,
    metadata,
    upsert,
    write_transaction,
)
from .tributo_platform_worker.contracts import PlatformError

TERMINAL = ("succeeded", "failed", "cancelled", "result_unconfirmed")
RESULT_WINDOW = timedelta(seconds=120)
_REMAINING = "result_seconds_remaining"

runs = sa.Table(
    "platform_runs",
    metadata,
    sa.Column("project", sa.String(128), primary_key=True),
    sa.Column("id", sa.Uuid(), primary_key=True),
    sa.Column("request_key", sa.String(128), nullable=False),
    sa.Column("request_digest", sa.String(64), nullable=False),
    sa.Column("request", JSON_DOCUMENT, nullable=False),
    sa.Column("created_at", UTCDateTime(), nullable=False),
    sa.UniqueConstraint("project", "request_key"),
)
attempts = sa.Table(
    "platform_attempts",
    metadata,
    sa.Column("project", sa.String(128), primary_key=True),
    sa.Column("id", sa.Uuid(), primary_key=True),
    sa.Column("run_id", sa.Uuid(), nullable=False),
    sa.Column("number", sa.Integer(), nullable=False),
    sa.Column("submission_id", sa.String(64), nullable=False),
    sa.Column("execution", JSON_DOCUMENT, nullable=False),
    sa.Column("state", sa.String(24), nullable=False),
    sa.Column("cancel_requested_at", UTCDateTime()),
    sa.Column("generation", sa.BigInteger(), nullable=False, server_default="0"),
    sa.Column("lease_until", UTCDateTime()),
    sa.Column("check_after", UTCDateTime(), nullable=False),
    sa.Column("ray_job_id", sa.String(128)),
    sa.Column(
        "submission_confirmed", sa.Boolean(), nullable=False, server_default=sa.false()
    ),
    sa.Column(
        "recovery_submitted", sa.Boolean(), nullable=False, server_default=sa.false()
    ),
    sa.Column("result_deadline", UTCDateTime()),
    sa.Column("diagnostic", sa.Text()),
    sa.Column("first_error", sa.Text()),
    sa.Column("stages", JSON_DOCUMENT, nullable=False),
    sa.Column("monitor", JSON_DOCUMENT),
    sa.Column("receipt", JSON_DOCUMENT),
    sa.ForeignKeyConstraint(
        ("project", "run_id"), ("platform_runs.project", "platform_runs.id")
    ),
    sa.UniqueConstraint("project", "run_id", "number"),
)


@dataclass(frozen=True)
class AttemptSpec:
    id: UUID
    submission_id: str
    execution: dict[str, Any]


def _latest_state() -> sa.ScalarSelect:
    return (
        sa.select(attempts.c.state)
        .where(attempts.c.project == runs.c.project, attempts.c.run_id == runs.c.id)
        .order_by(attempts.c.number.desc())
        .limit(1)
        .correlate(runs)
        .scalar_subquery()
    )


def latest_attempt_id() -> sa.ScalarSelect:
    return (
        sa.select(attempts.c.id)
        .where(attempts.c.project == runs.c.project, attempts.c.run_id == runs.c.id)
        .order_by(attempts.c.number.desc())
        .limit(1)
        .correlate(runs)
        .scalar_subquery()
    )


def run_activity(
    platform: PlatformStore, start: date, days: int, zone: ZoneInfo
) -> list[Mapping[str, Any]]:
    """Count each run once on its local creation date, using its latest attempt."""
    kind = sa.func.coalesce(runs.c.request["kind"].as_string(), "training")
    latest_id = latest_attempt_id()
    day = (
        sa.func.studio_day(zone.key, runs.c.created_at, type_=sa.Date)
        if platform.engine.dialect.name == "sqlite"
        else sa.cast(sa.func.timezone(zone.key, runs.c.created_at), sa.Date)
    )
    recent = (
        sa.select(
            day.label("day"),
            kind.label("kind"),
            attempts.c.state,
            attempts.c.execution["algorithm"].as_string().label("algorithm"),
            attempts.c.receipt["sink"]["rows_written"]
            .as_string()
            .label("rows_written"),
        )
        .select_from(runs)
        .join(
            attempts,
            sa.and_(attempts.c.project == runs.c.project, attempts.c.id == latest_id),
        )
        .where(
            runs.c.project == platform.project,
            runs.c.created_at >= datetime.combine(start, time.min, zone),
            runs.c.created_at
            < datetime.combine(start + timedelta(days=days), time.min, zone),
            kind.in_(("training", "prediction")),
        )
        .subquery()
    )
    query = sa.select(
        recent.c.day,
        recent.c.kind,
        recent.c.state,
        recent.c.algorithm,
        sa.func.count().label("total"),
        sa.func.sum(sa.cast(recent.c.rows_written, sa.BigInteger)).label(
            "rows_written"
        ),
    ).group_by(recent.c.day, recent.c.kind, recent.c.state, recent.c.algorithm)
    with platform.engine.connect() as connection:
        return list(connection.execute(query).mappings())


class RunStore:
    def __init__(self, platform: PlatformStore, *, kind: str = "training") -> None:
        self.engine = platform.engine
        self.project = platform.project
        self.kind = kind

    def create(
        self,
        run_id: UUID,
        request_key: str,
        request_digest: str,
        request: dict[str, Any],
        attempt: AttemptSpec,
    ) -> UUID:
        """Persist one run and its first attempt atomically."""
        with write_transaction(self.engine) as connection:
            created = connection.scalar(
                upsert(self.engine, runs)
                .values(
                    project=self.project,
                    id=run_id,
                    request_key=request_key,
                    request_digest=request_digest,
                    request=request,
                    created_at=sa.func.now(),
                )
                .on_conflict_do_nothing(
                    index_elements=[runs.c.project, runs.c.request_key]
                )
                .returning(runs.c.id)
            )
            if created is not None:
                self._insert_attempt(connection, run_id, 1, attempt)
                return created
            existing = self._check_request(connection, request_key, request_digest)
            assert existing is not None
            return existing

    def find_request(self, request_key: str, request_digest: str) -> UUID | None:
        with self.engine.connect() as connection:
            return self._check_request(connection, request_key, request_digest)

    def _check_request(
        self, connection: sa.Connection, request_key: str, request_digest: str
    ) -> UUID | None:
        existing = connection.execute(
            sa.select(runs.c.id, runs.c.request_digest).where(
                runs.c.project == self.project, runs.c.request_key == request_key
            )
        ).one_or_none()
        if existing is None:
            return None
        if existing.request_digest != request_digest:
            raise PlatformError("This request key already identifies a different run.")
        return existing.id

    def read(self, run_id: UUID) -> tuple[Mapping[str, Any], list[Mapping[str, Any]]]:
        with self.engine.connect() as connection:
            run = connection.execute(self._select_run(run_id)).mappings().one_or_none()
            if run is None:
                raise PlatformError("The selected run was not found.", 404)
            history = (
                connection.execute(
                    self._select_attempts(run_id).order_by(attempts.c.number.desc())
                )
                .mappings()
                .all()
            )
        return run, list(history)

    def list(
        self, *, dataset_revision: UUID | None = None, offset: int = 0
    ) -> list[Mapping[str, Any]]:
        query = sa.select(runs, _latest_state().label("state")).where(
            runs.c.project == self.project, self._kind()
        )
        if dataset_revision is not None:
            revision = str(dataset_revision)
            related = sa.or_(
                attempts.c.execution["dataset_revision"].as_string() == revision,
                *(
                    attempts.c.execution["dataset_revisions"][role].as_string()
                    == revision
                    for role in ("train", "validation", "val", "test")
                ),
                *(
                    attempts.c.execution["inputs"][role]["mapping"][
                        "revision"
                    ].as_string()
                    == revision
                    for role in ("train", "validation", "val", "test")
                ),
            )
            query = query.where(
                self._select_attempts(runs.c.id).where(related).exists()
            )
        with self.engine.connect() as connection:
            return list(
                connection.execute(
                    query.order_by(runs.c.created_at.desc(), runs.c.id.desc())
                    .offset(offset)
                    .limit(100)
                ).mappings()
            )

    def active(self) -> list[dict[str, Any]]:
        # Active attempts must remain discoverable beyond the history page limit.
        query = (
            sa.select(
                attempts.c.id,
                attempts.c.run_id,
                attempts.c.state,
                attempts.c.execution,
                attempts.c.monitor,
                attempts.c.cancel_requested_at,
                runs.c.created_at,
            )
            .select_from(attempts.join(runs))
            .where(
                runs.c.project == self.project,
                self._kind(),
                attempts.c.state.not_in(TERMINAL),
            )
        )
        with self.engine.connect() as connection:
            rows = (
                connection.execute(query.order_by(runs.c.created_at.desc()))
                .mappings()
                .all()
            )
        result = []
        for row in rows:
            execution = row["execution"]
            policy = execution.get("request", {}).get("execution", {})
            monitor = row["monitor"] or {}
            result.append(
                {
                    "id": row["run_id"],
                    "attempt_id": row["id"],
                    "state": row["state"],
                    "created_at": row["created_at"],
                    "algorithm": execution.get("algorithm"),
                    "workers": execution.get("workers", policy.get("concurrency")),
                    "cpus": execution.get(
                        "cpus_per_worker", policy.get("num_cpus_per_actor")
                    ),
                    "started_ms": monitor.get("started_ms"),
                    "last_progress": monitor.get("last_progress"),
                    "cancel_requested": row["cancel_requested_at"] is not None,
                    "log_level": execution.get("log_level", "INFO"),
                }
            )
        return result

    def retry(self, run_id: UUID, attempt: AttemptSpec) -> None:
        with write_transaction(self.engine) as connection:
            current = self._lock_current_attempt(connection, run_id)
            if current["state"] not in ("failed", "cancelled"):
                raise PlatformError("Only a failed or cancelled run can be retried.")
            self._insert_attempt(connection, run_id, current["number"] + 1, attempt)

    def cancel(self, run_id: UUID, attempt_id: UUID | None = None) -> None:
        with write_transaction(self.engine) as connection:
            current = self._lock_current_attempt(connection, run_id)
            if attempt_id is not None and current["id"] != attempt_id:
                raise PlatformError(
                    "The active attempt changed. Refresh before cancelling."
                )
            if (
                current["state"] in TERMINAL
                or current["cancel_requested_at"] is not None
            ):
                return
            values: dict[str, Any] = {
                "cancel_requested_at": sa.func.now(),
                "check_after": sa.func.now(),
            }
            if current["state"] == "pending_submission":
                values.update(
                    state="cancelled",
                    lease_until=None,
                    stages=self._record_stage("cancelled"),
                )
            connection.execute(
                attempts.update().where(self._attempt_id(current["id"])).values(values)
            )
            append(
                connection,
                self.project,
                current["id"],
                entry("cancelling", "Cancellation requested", level="WARNING"),
            )
            if values.get("state") == "cancelled":
                append(
                    connection, self.project, current["id"], state_entry("cancelled")
                )

    def recheck_result(
        self, run_id: UUID, *, local_cluster_id: str | None = None
    ) -> None:
        with write_transaction(self.engine) as connection:
            current = self._lock_current_attempt(connection, run_id)
            if current["state"] != "result_unconfirmed":
                raise PlatformError("Only an unconfirmed result can be checked again.")
            if (
                local_cluster_id is not None
                and current["execution"]["cluster_id"] != local_cluster_id
            ):
                raise PlatformError(
                    "The original local runtime stopped. Its result cannot be rechecked."
                )
            connection.execute(
                attempts.update()
                .where(self._attempt_id(current["id"]))
                .values(
                    state="confirming",
                    stages=self._record_stage("confirming"),
                    check_after=self._clock(),
                    monitor={
                        k: v
                        for k, v in (current["monitor"] or {}).items()
                        if k != _REMAINING
                    },
                    # Prediction rechecks share the first confirmation's verifier queue.
                    result_deadline=None
                    if self.kind == "prediction"
                    else self._clock(RESULT_WINDOW),
                )
            )

            append(
                connection,
                self.project,
                current["id"],
                entry("confirming", "Result recheck requested"),
            )

    def interrupt_local_attempts(self) -> None:
        """Fence unfinished jobs from a previous, exclusively owned local runtime."""
        with write_transaction(self.engine) as connection:
            for pending, terminal in ((True, "failed"), (False, "result_unconfirmed")):
                condition = attempts.c.state == "pending_submission"
                interrupted = (
                    connection.execute(
                        attempts.update()
                        .where(
                            attempts.c.project == self.project,
                            attempts.c.state.not_in(TERMINAL),
                            condition if pending else ~condition,
                        )
                        .values(
                            state=terminal,
                            stages=self._record_stage(terminal),
                            diagnostic="The previous local Studio runtime stopped before completion was recorded.",
                            generation=attempts.c.generation + 1,
                            lease_until=None,
                        )
                        .returning(attempts.c.id)
                    )
                    .scalars()
                    .all()
                )
                for attempt_id in interrupted:
                    append(
                        connection,
                        self.project,
                        attempt_id,
                        entry(
                            "diagnostic",
                            "Local runtime stopped before completion was recorded",
                            level="WARNING",
                        ),
                        state_entry(terminal),
                    )

    def claim(self, duration: timedelta) -> Mapping[str, Any] | None:
        now = self._clock()
        with write_transaction(self.engine) as connection:
            candidate = connection.scalar(
                sa.select(attempts.c.id)
                .where(
                    attempts.c.project == self.project,
                    attempts.c.state.not_in(TERMINAL),
                    attempts.c.check_after <= now,
                    sa.or_(
                        attempts.c.lease_until.is_(None), attempts.c.lease_until <= now
                    ),
                )
                .order_by(attempts.c.check_after, attempts.c.id)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if candidate is None:
                return None
            return (
                connection.execute(
                    attempts.update()
                    .where(self._attempt_id(candidate))
                    .values(
                        generation=attempts.c.generation + 1,
                        lease_until=self._clock(duration),
                    )
                    .returning(*attempts.c)
                )
                .mappings()
                .one()
            )

    def mark_submitting(self, claim: Mapping[str, Any]) -> bool:
        """Fence the one-way transition before any request may reach Ray."""
        with write_transaction(self.engine) as connection:
            changed = (
                connection.scalar(
                    self._claimed_update(claim)
                    .where(
                        attempts.c.state == "pending_submission",
                        attempts.c.cancel_requested_at.is_(None),
                    )
                    .values(state="submitting", stages=self._record_stage("submitting"))
                    .returning(attempts.c.id)
                )
                is not None
            )
            if changed:
                append(
                    connection,
                    self.project,
                    claim["id"],
                    entry(
                        "preparing", "Dispatch checks passed", component="Controller"
                    ),
                    state_entry("submitting"),
                )
            return changed

    def renew_confirmation(self, claim: Mapping[str, Any], duration: timedelta) -> bool:
        """Never revive an expired or superseded verification lease."""
        with write_transaction(self.engine) as connection:
            return (
                connection.scalar(
                    self._claimed_update(claim)
                    .where(attempts.c.state == "confirming")
                    .values(lease_until=self._clock(duration))
                    .returning(attempts.c.id)
                )
                is not None
            )

    def holds_claim(self, claim: Mapping[str, Any]) -> bool:
        with self.engine.connect() as connection:
            return (
                connection.scalar(
                    sa.select(attempts.c.id).where(*self._claim_conditions(claim))
                )
                is not None
            )

    def mark_submission_confirmed(
        self, claim: Mapping[str, Any], monitor: dict[str, Any] | None = None
    ) -> None:
        with write_transaction(self.engine) as connection:
            values = dict(monitor) if monitor is not None else {}
            events = values.pop("_entries", None)
            before = connection.execute(
                sa.select(attempts.c.monitor, attempts.c.submission_confirmed)
                .where(*self._claim_conditions(claim))
                .with_for_update()
            ).first()
            if not before:
                return
            previous = before.monitor or {}
            if monitor is not None and previous.get("cursor") != (
                claim.get("monitor") or {}
            ).get("cursor"):
                return
            saved = connection.scalar(
                self._claimed_update(claim)
                .values(
                    submission_confirmed=True,
                    **({"monitor": values} if monitor is not None else {}),
                )
                .returning(attempts.c.id)
            )
            if not saved:
                return
            if not before.submission_confirmed:
                append(
                    connection,
                    self.project,
                    saved,
                    entry(
                        "submitted", "Ray submission accepted", component="Controller"
                    ),
                )
            if events is None and values.get("lines"):
                from .monitoring import _decode

                events = [_decode(line) for line in values["lines"]]
            if values.get("started_ms") and not previous.get("started_ms"):
                append(
                    connection,
                    self.project,
                    saved,
                    entry(
                        "running",
                        "Ray job started",
                        component="Runtime",
                        at=datetime.fromtimestamp(values["started_ms"] / 1000, UTC),
                    ),
                )
            if events:
                append(connection, self.project, saved, *events)
            if values.get("ended_ms") and not previous.get("ended_ms"):
                append(
                    connection,
                    self.project,
                    saved,
                    entry(
                        "confirming",
                        "Ray job ended",
                        component="Runtime",
                        at=datetime.fromtimestamp(values["ended_ms"] / 1000, UTC),
                    ),
                )

    def reserve_recovery(self, claim: Mapping[str, Any]) -> bool:
        with write_transaction(self.engine) as connection:
            return (
                connection.scalar(
                    self._claimed_update(claim)
                    .where(
                        attempts.c.state == "submitting",
                        attempts.c.submission_confirmed.is_(False),
                        attempts.c.recovery_submitted.is_(False),
                        attempts.c.cancel_requested_at.is_(None),
                    )
                    .values(recovery_submitted=True)
                    .returning(attempts.c.id)
                )
                is not None
            )

    def _result_deadline(self) -> sa.ColumnElement:
        return sa.func.coalesce(attempts.c.result_deadline, self._clock(RESULT_WINDOW))

    def resume_confirmation(self, claim: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """Restore a paused receipt window before the next Ray or storage lookup."""
        monitor = dict(claim.get("monitor") or {})
        remaining = monitor.pop(_REMAINING, None)
        if remaining is None:
            return claim
        with write_transaction(self.engine) as connection:
            deadline = connection.scalar(
                self._claimed_update(claim)
                .where(attempts.c.state == "confirming")
                .values(
                    monitor=monitor,
                    result_deadline=self._clock(timedelta(seconds=remaining)),
                )
                .returning(attempts.c.result_deadline)
            )
        if deadline is None:
            return None
        return {**claim, "monitor": monitor, "result_deadline": deadline}

    def mark_confirming(self, claim: Mapping[str, Any]) -> datetime | None:
        with write_transaction(self.engine) as connection:
            before = connection.scalar(
                sa.select(attempts.c.state)
                .where(*self._claim_conditions(claim))
                .with_for_update()
            )
            deadline = connection.scalar(
                self._claimed_update(claim)
                .values(
                    state="confirming",
                    submission_confirmed=True,
                    result_deadline=self._result_deadline(),
                    stages=sa.case(
                        (
                            attempts.c.state != "confirming",
                            self._record_stage("confirming"),
                        ),
                        else_=attempts.c.stages,
                    ),
                )
                .returning(attempts.c.result_deadline)
            )

            if deadline and before != "confirming":
                append(connection, self.project, claim["id"], state_entry("confirming"))
            return deadline

    def complete_check(
        self,
        claim: Mapping[str, Any],
        state: str,
        *,
        delay: timedelta = timedelta(),
        ray_job_id: str | None = None,
        diagnostic: str | None = None,
        receipt: dict[str, Any] | None = None,
        waiting_for_verifier: bool = False,
    ) -> bool:
        values: dict[str, Any] = {
            "state": state,
            "lease_until": None,
            "check_after": self._clock(delay),
            "diagnostic": diagnostic,
            "stages": sa.case(
                (attempts.c.state != state, self._record_stage(state)),
                else_=attempts.c.stages,
            ),
        }
        if state == "confirming" and not waiting_for_verifier:
            # A failed Ray lookup can precede mark_confirming. Bound those retries too.
            values["result_deadline"] = self._result_deadline()
        if ray_job_id is not None:
            values["ray_job_id"] = ray_job_id
        if state == "failed" and diagnostic is not None:
            values["first_error"] = sa.func.coalesce(attempts.c.first_error, diagnostic)
        if receipt is not None:
            values["receipt"] = receipt
        with write_transaction(self.engine) as connection:
            before = connection.execute(
                sa.select(attempts.c.state, attempts.c.diagnostic)
                .where(*self._claim_conditions(claim))
                .with_for_update()
            ).first()
            if before is None:
                return False
            if waiting_for_verifier and claim.get("result_deadline") is not None:
                # Freeze once, under the same lease as the queue transition.
                # Later polls (including after restart) keep this exact budget.
                now = connection.scalar(
                    sa.select(sa.type_coerce(self._clock(), UTCDateTime()))
                )
                remaining = (claim["result_deadline"] - now).total_seconds()
                values["monitor"] = {
                    **(claim.get("monitor") or {}),
                    _REMAINING: max(0, remaining),
                }
                values["result_deadline"] = None
            saved = connection.scalar(
                self._claimed_update(claim).values(values).returning(attempts.c.id)
            )
            if not saved:
                return False
            if diagnostic and diagnostic != before.diagnostic:
                append(
                    connection,
                    self.project,
                    saved,
                    entry(
                        "diagnostic",
                        diagnostic,
                        component="Controller",
                        level="ERROR" if state == "failed" else "WARNING",
                    ),
                )
            if before.state != state:
                append(connection, self.project, saved, state_entry(state))
            return True

    def _insert_attempt(
        self, connection: sa.Connection, run_id: UUID, number: int, attempt: AttemptSpec
    ) -> None:
        connection.execute(
            attempts.insert().values(
                project=self.project,
                id=attempt.id,
                run_id=run_id,
                number=number,
                submission_id=attempt.submission_id,
                execution=attempt.execution,
                state="pending_submission",
                check_after=sa.func.now(),
                stages=["pending_submission"],
            )
        )

        append(
            connection,
            self.project,
            attempt.id,
            state_entry("pending_submission"),
            entry(
                "preparing",
                "Request validated and queued for dispatch",
                component="Server",
            ),
        )

    def _select_run(self, run_id: UUID) -> sa.Select:
        return sa.select(runs).where(
            runs.c.project == self.project, runs.c.id == run_id, self._kind()
        )

    def _kind(self) -> sa.ColumnElement[bool]:
        return (
            sa.func.coalesce(runs.c.request["kind"].as_string(), "training")
            == self.kind
        )

    def _select_attempts(self, run_id: UUID | sa.Column) -> sa.Select:
        return sa.select(attempts).where(
            attempts.c.project == self.project, attempts.c.run_id == run_id
        )

    def _lock_current_attempt(
        self, connection: sa.Connection, run_id: UUID
    ) -> Mapping[str, Any]:
        if (
            connection.execute(self._select_run(run_id).with_for_update()).first()
            is None
        ):
            raise PlatformError("The selected run was not found.", 404)
        return (
            connection.execute(
                self._select_attempts(run_id)
                .order_by(attempts.c.number.desc())
                .limit(1)
                .with_for_update()
            )
            .mappings()
            .one()
        )

    def _attempt_id(self, attempt_id: UUID) -> sa.ColumnElement[bool]:
        return sa.and_(attempts.c.project == self.project, attempts.c.id == attempt_id)

    def _claim_conditions(
        self, claim: Mapping[str, Any]
    ) -> tuple[sa.ColumnElement[bool], ...]:
        return (
            self._attempt_id(claim["id"]),
            attempts.c.generation == claim["generation"],
            attempts.c.lease_until > self._clock(),
            attempts.c.state.not_in(TERMINAL),
        )

    def _claimed_update(self, claim: Mapping[str, Any]) -> sa.Update:
        return attempts.update().where(*self._claim_conditions(claim))

    def _clock(self, delay: timedelta = timedelta()) -> sa.ColumnElement:
        if self.engine.dialect.name == "sqlite":
            return sa.func.studio_clock(delay.total_seconds(), type_=UTCDateTime())
        now = sa.func.clock_timestamp()
        return now + delay if delay else now

    def _record_stage(self, state: str) -> sa.ColumnElement:
        if self.engine.dialect.name == "sqlite":
            return sa.func.json_insert(attempts.c.stages, "$[#]", state)
        return attempts.c.stages.op("||")(sa.cast([state], JSONB))
