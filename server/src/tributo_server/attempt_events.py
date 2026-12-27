"""Append attempt events in the same transaction as the corresponding state change."""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import sqlalchemy as sa

from .platform_store import UTCDateTime, metadata

events = sa.Table(
    "platform_attempt_events",
    metadata,
    sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
    sa.Column("project", sa.String(128), nullable=False),
    sa.Column("attempt_id", sa.Uuid(), nullable=False),
    sa.Column("at", UTCDateTime(), nullable=False),
    sa.Column("observed", sa.Boolean(), nullable=False),
    sa.Column("level", sa.String(12), nullable=False),
    sa.Column("component", sa.String(20), nullable=False),
    sa.Column("phase", sa.String(40), nullable=False),
    sa.Column("message", sa.Text(), nullable=False),
    sa.ForeignKeyConstraint(
        ["project", "attempt_id"], ["platform_attempts.project", "platform_attempts.id"]
    ),
    sa.Index("ix_attempt_events_cursor", "project", "attempt_id", "id"),
)
STATE_PHASES = {
    "pending_submission": "submitted",
    "submitting": "preparing",
    "queued": "queued",
    "running": "running",
    "confirming": "confirming",
    "result_unconfirmed": "result_unconfirmed",
    "failed": "failed",
    "cancelled": "cancelled",
    "succeeded": "succeeded",
}


def entry(
    phase: str,
    message: str,
    *,
    level: str = "INFO",
    component: str = "Server",
    at: datetime | None = None,
    observed: bool = False,
) -> dict[str, Any]:
    return {
        "at": at or datetime.now(UTC),
        "level": level,
        "component": component,
        "phase": phase,
        "message": message,
        "observed": observed,
    }


def state_entry(state: str) -> dict[str, Any]:
    severity = {"failed": "ERROR", "result_unconfirmed": "WARNING"}.get(state, "INFO")
    return entry(STATE_PHASES[state], state.replace("_", " "), level=severity)


def append(
    db: sa.Connection, project: str, attempt: UUID, *entries: dict[str, Any]
) -> None:
    if entries:
        db.execute(
            events.insert(),
            [{"project": project, "attempt_id": attempt, **event} for event in entries],
        )


def read_page(engine: sa.Engine, project: str, attempt: UUID, after: int, limit: int):
    query = (
        sa.select(
            events.c.id,
            events.c.at,
            events.c.observed,
            events.c.phase,
            events.c.component,
            events.c.level,
            events.c.message,
        )
        .where(
            events.c.project == project,
            events.c.attempt_id == attempt,
            events.c.id > after,
        )
        .order_by(events.c.id)
        .limit(limit + 1)
    )
    with engine.connect() as db:
        return [dict(row) for row in db.execute(query).mappings()]
