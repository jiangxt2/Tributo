"""Project-scoped Studio drafts and connection check receipts."""

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID

import sqlalchemy as sa
from fastapi import APIRouter
from pydantic import Field

from tributo.algorithms.api.models import _credential_paths as algorithm_credentials
from tributo.data.refs import _credential_paths as data_credentials

from .platform_store import PlatformStore, UTCDateTime, metadata, upsert
from .tributo_platform_worker.contracts import PlatformError, PlatformModel

checks = sa.Table(
    "platform_connection_checks",
    metadata,
    sa.Column("project", sa.String(128), primary_key=True),
    sa.Column("revision", sa.Uuid(), primary_key=True),
    sa.Column("pending", sa.Boolean(), primary_key=True),
    sa.Column("fingerprint", sa.String(64), nullable=False),
    sa.Column("passed", sa.Boolean(), nullable=False),
    sa.Column("checked_at", UTCDateTime(), nullable=False),
)


def _fingerprint(settings: PlatformModel) -> str:
    normalized = json.dumps(
        settings.model_dump(mode="json", exclude_none=True), sort_keys=True
    )
    return hashlib.sha256(normalized.encode()).hexdigest()


def check_and_record(
    store: PlatformStore,
    revision: UUID | None,
    settings: PlatformModel,
    perform: Callable[[], None],
    *,
    pending: bool = False,
) -> dict[str, Any]:
    passed = False
    try:
        perform()
        passed = True
    finally:
        checked_at = datetime.now(UTC)
        if revision is not None:
            values = {
                "fingerprint": _fingerprint(settings),
                "passed": passed,
                "checked_at": checked_at,
            }
            statement = upsert(store.engine, checks).values(
                project=store.project, revision=revision, pending=pending, **values
            )
            with store.engine.begin() as connection:
                if pending:
                    connection.execute(
                        checks.delete().where(
                            checks.c.project == store.project,
                            checks.c.pending.is_(True),
                            checks.c.checked_at < checked_at - timedelta(days=1),
                        )
                    )
                connection.execute(
                    statement.on_conflict_do_update(
                        index_elements=[
                            checks.c.project,
                            checks.c.revision,
                            checks.c.pending,
                        ],
                        set_=values,
                    )
                )
    return {"connected": True, "checked_at": checked_at.isoformat()}


def attach_check(
    store: PlatformStore, ticket: UUID | None, revision: UUID, settings: PlatformModel
) -> None:
    # The browser only supplies a handle. A server check of the exact saved settings is required.
    if ticket is None:
        return
    with store.engine.begin() as connection:
        connection.execute(
            checks.update()
            .where(
                checks.c.project == store.project,
                checks.c.pending.is_(True),
                checks.c.revision == ticket,
                checks.c.fingerprint == _fingerprint(settings),
                checks.c.checked_at >= datetime.now(UTC) - timedelta(days=1),
            )
            .values(revision=revision, pending=False)
        )


def load_checks(store: PlatformStore, items: list[dict[str, Any]]) -> None:
    by_revision = {item["revision"]: item for item in items}
    if not by_revision:
        return
    with store.engine.connect() as connection:
        for row in connection.execute(
            sa.select(checks).where(
                checks.c.project == store.project,
                checks.c.pending.is_(False),
                checks.c.revision.in_(by_revision),
            )
        ):
            by_revision[row.revision]["last_check"] = {
                "passed": row.passed,
                "checked_at": row.checked_at.isoformat(),
            }


class Draft(PlatformModel):
    kind: Literal["training", "prediction"]
    name: str = Field(min_length=1, max_length=128)
    content: dict[str, Any]


def _validate_draft(body: Draft) -> None:
    if len(body.model_dump_json().encode()) > 256 * 1024:
        raise PlatformError("Draft is too large.", 422)

    # Keep the original strings for lossless SDK JSON round trips. Inspect nested
    # JSON as well as the outer payload so quoted credentials cannot slip through.
    def unique_keys(items):
        decoded = dict(items)
        if len(decoded) != len(items):
            raise ValueError
        return decoded

    def inspect(value: Any) -> None:
        if isinstance(value, dict):
            for child in value.values():
                inspect(child)
        elif isinstance(value, list):
            for child in value:
                inspect(child)
        elif isinstance(value, str) and value.lstrip().startswith(("{", "[")):
            decoded = json.loads(value, object_pairs_hook=unique_keys)
            if algorithm_credentials(decoded) or data_credentials(decoded):
                raise ValueError
            inspect(decoded)

    try:
        raw = body.model_dump()
        if algorithm_credentials(raw) or data_credentials(raw):
            raise ValueError
        inspect(raw)
    except (ValueError, RecursionError):
        raise PlatformError(
            "Use valid JSON and remove credentials before saving.", 422
        ) from None


def draft_routes(store: PlatformStore) -> APIRouter:
    router = APIRouter(prefix="/drafts")

    @router.get("")
    def listing(kind: Literal["training", "prediction"]):
        rows = store.list(kind + "_draft")
        return sorted(
            (
                {key: row[key] for key in ("id", "revision", "name", "updated_at")}
                for row in rows
            ),
            key=lambda row: row["updated_at"],
            reverse=True,
        )

    @router.get("/{revision}")
    def read(revision: UUID, kind: Literal["training", "prediction"]):
        return store.read(kind + "_draft", revision)

    @router.post("")
    def save(body: Draft, entity: UUID | None = None):
        _validate_draft(body)
        saved = store.save(
            body.kind + "_draft",
            {
                **body.model_dump(mode="json"),
                "updated_at": datetime.now(UTC).isoformat(),
            },
            entity=entity,
        )
        return {"id": saved["id"], "revision": saved["revision"]}

    return router
