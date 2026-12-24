"""Project-scoped run state and short-lived Controller claims."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, insert

from .platform_store import PlatformStore, metadata
from .tributo_platform_worker.contracts import PlatformError

TERMINAL = ("succeeded", "failed", "cancelled", "result_unconfirmed")
RESULT_WINDOW = timedelta(seconds=120)

runs = sa.Table(
    "platform_runs",
    metadata,
    sa.Column("project", sa.String(128), primary_key=True),
    sa.Column("id", sa.Uuid(), primary_key=True),
    sa.Column("request_key", sa.String(128), nullable=False),
    sa.Column("request_digest", sa.String(64), nullable=False),
    sa.Column("request", JSONB, nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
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
    sa.Column("execution", JSONB, nullable=False),
    sa.Column("state", sa.String(24), nullable=False),
    sa.Column("cancel_requested_at", sa.DateTime(timezone=True)),
    sa.Column("generation", sa.BigInteger(), nullable=False, server_default="0"),
    sa.Column("lease_until", sa.DateTime(timezone=True)),
    sa.Column("check_after", sa.DateTime(timezone=True), nullable=False),
    sa.Column("ray_job_id", sa.String(128)),
    sa.Column(
        "submission_confirmed", sa.Boolean(), nullable=False, server_default=sa.false()
    ),
    sa.Column(
        "recovery_submitted", sa.Boolean(), nullable=False, server_default=sa.false()
    ),
    sa.Column("result_deadline", sa.DateTime(timezone=True)),
    sa.Column("diagnostic", sa.Text()),
    sa.Column("first_error", sa.Text()),
    sa.Column("stages", JSONB, nullable=False),
    sa.Column("receipt", JSONB),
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
        with self.engine.begin() as connection:
            created = connection.scalar(
                insert(runs)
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

    def list(self, *, dataset_revision: UUID | None = None) -> list[Mapping[str, Any]]:
        latest = (
            self._select_attempts(runs.c.id)
            .with_only_columns(attempts.c.state)
            .order_by(attempts.c.number.desc())
            .limit(1)
            .scalar_subquery()
        )
        query = sa.select(runs, latest.label("state")).where(
            runs.c.project == self.project, self._kind()
        )
        if dataset_revision is not None:
            revision = str(dataset_revision)
            related = sa.or_(
                *(
                    attempts.c.execution["inputs"][role]["mapping"]["revision"].astext
                    == revision
                    for role in ("train", "validation")
                )
            )
            query = query.where(
                self._select_attempts(runs.c.id).where(related).exists()
            )
        with self.engine.connect() as connection:
            return list(
                connection.execute(
                    query.order_by(runs.c.created_at.desc(), runs.c.id.desc()).limit(
                        100
                    )
                ).mappings()
            )

    def retry(self, run_id: UUID, attempt: AttemptSpec) -> None:
        with self.engine.begin() as connection:
            current = self._lock_current_attempt(connection, run_id)
            if current["state"] not in ("failed", "cancelled"):
                raise PlatformError("Only a failed or cancelled run can be retried.")
            self._insert_attempt(connection, run_id, current["number"] + 1, attempt)

    def cancel(self, run_id: UUID) -> None:
        with self.engine.begin() as connection:
            current = self._lock_current_attempt(connection, run_id)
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
                    stages=_record_stage("cancelled"),
                )
            connection.execute(
                attempts.update().where(self._attempt_id(current["id"])).values(values)
            )

    def recheck_result(self, run_id: UUID) -> None:
        with self.engine.begin() as connection:
            current = self._lock_current_attempt(connection, run_id)
            if current["state"] != "result_unconfirmed":
                raise PlatformError("Only an unconfirmed result can be checked again.")
            connection.execute(
                attempts.update()
                .where(self._attempt_id(current["id"]))
                .values(
                    state="confirming",
                    check_after=sa.func.clock_timestamp(),
                    result_deadline=sa.func.clock_timestamp() + RESULT_WINDOW,
                )
            )

    def claim(self, duration: timedelta) -> Mapping[str, Any] | None:
        now = sa.func.clock_timestamp()
        with self.engine.begin() as connection:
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
                        generation=attempts.c.generation + 1, lease_until=now + duration
                    )
                    .returning(*attempts.c)
                )
                .mappings()
                .one()
            )

    def mark_submitting(self, claim: Mapping[str, Any]) -> bool:
        """Fence the one-way transition before any request may reach Ray."""
        with self.engine.begin() as connection:
            return (
                connection.scalar(
                    self._claimed_update(claim)
                    .where(
                        attempts.c.state == "pending_submission",
                        attempts.c.cancel_requested_at.is_(None),
                    )
                    .values(state="submitting", stages=_record_stage("submitting"))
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

    def mark_submission_confirmed(self, claim: Mapping[str, Any]) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                self._claimed_update(claim).values(submission_confirmed=True)
            )

    def reserve_recovery(self, claim: Mapping[str, Any]) -> bool:
        with self.engine.begin() as connection:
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

    def mark_confirming(self, claim: Mapping[str, Any]) -> datetime | None:
        with self.engine.begin() as connection:
            return connection.scalar(
                self._claimed_update(claim)
                .values(
                    state="confirming",
                    submission_confirmed=True,
                    result_deadline=sa.func.coalesce(
                        attempts.c.result_deadline,
                        sa.func.clock_timestamp() + RESULT_WINDOW,
                    ),
                    stages=sa.case(
                        (attempts.c.state != "confirming", _record_stage("confirming")),
                        else_=attempts.c.stages,
                    ),
                )
                .returning(attempts.c.result_deadline)
            )

    def complete_check(
        self,
        claim: Mapping[str, Any],
        state: str,
        *,
        delay: timedelta = timedelta(),
        ray_job_id: str | None = None,
        diagnostic: str | None = None,
        receipt: dict[str, Any] | None = None,
    ) -> bool:
        values: dict[str, Any] = {
            "state": state,
            "lease_until": None,
            "check_after": sa.func.clock_timestamp() + delay,
            "diagnostic": diagnostic,
            "stages": sa.case(
                (attempts.c.state != state, _record_stage(state)),
                else_=attempts.c.stages,
            ),
        }
        if ray_job_id is not None:
            values["ray_job_id"] = ray_job_id
        if state == "failed" and diagnostic is not None:
            values["first_error"] = sa.func.coalesce(attempts.c.first_error, diagnostic)
        if receipt is not None:
            values["receipt"] = receipt
        with self.engine.begin() as connection:
            return (
                connection.scalar(
                    self._claimed_update(claim).values(values).returning(attempts.c.id)
                )
                is not None
            )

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
            attempts.c.lease_until > sa.func.clock_timestamp(),
            attempts.c.state.not_in(TERMINAL),
        )

    def _claimed_update(self, claim: Mapping[str, Any]) -> sa.Update:
        return attempts.update().where(*self._claim_conditions(claim))


def _record_stage(state: str) -> sa.ColumnElement:
    return attempts.c.stages.op("||")(sa.cast([state], JSONB))
