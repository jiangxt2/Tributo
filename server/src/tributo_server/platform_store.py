"""Append-only project metadata backed by the shared platform migration chain."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from sqlite3 import Connection as SQLiteConnection
from typing import Any
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.dialects import postgresql, sqlite

from .tributo_platform_worker.contracts import PlatformError

JSON_DOCUMENT = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


class UTCDateTime(sa.TypeDecorator[datetime]):
    """Return aware instants even when SQLite stores UTC without an offset."""

    impl = sa.DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None and value.tzinfo is not None:
            return value.astimezone(UTC)
        return value

    def process_result_value(self, value, dialect):
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value


def upsert(engine: sa.Engine, table: sa.Table):
    return (
        sqlite.insert(table)
        if engine.dialect.name == "sqlite"
        else postgresql.insert(table)
    )


@contextmanager
def write_transaction(engine: sa.Engine) -> Iterator[sa.Connection]:
    with engine.begin() as connection:
        # Reserve the writer before reading the current attempt or migration head.
        if engine.dialect.name == "sqlite":
            connection.exec_driver_sql("BEGIN IMMEDIATE")
        yield connection


def _sqlite_connect(db: SQLiteConnection, _record: object) -> None:
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA busy_timeout=10000")

    def instant(seconds: float) -> str:
        now = datetime.now(UTC) + timedelta(seconds=seconds)
        return now.replace(tzinfo=None).isoformat(" ", timespec="microseconds")

    def local_day(zone: str, timestamp: str) -> str:
        instant = datetime.fromisoformat(timestamp).replace(tzinfo=UTC)
        return instant.astimezone(ZoneInfo(zone)).date().isoformat()

    db.create_function("studio_clock", 1, instant)
    db.create_function("studio_day", 2, local_day)


def database_engine(url: str | sa.URL) -> sa.Engine:
    parsed = sa.make_url(url)
    if parsed.get_backend_name() == "sqlite":
        if not parsed.database or parsed.database == ":memory:":
            raise ValueError("Studio requires a file-backed SQLite database.")
        engine = sa.create_engine(parsed, connect_args={"check_same_thread": False})
        sa.event.listen(engine, "connect", _sqlite_connect)
        return engine
    return postgres_engine(parsed)


metadata = sa.MetaData()
entities = sa.Table(
    "platform_entities",
    metadata,
    sa.Column("project", sa.String, primary_key=True),
    sa.Column("kind", sa.String, primary_key=True),
    sa.Column("id", sa.Uuid, primary_key=True),
    sa.Column("head", sa.Uuid, nullable=False),
)
revisions = sa.Table(
    "platform_revisions",
    metadata,
    sa.Column("project", sa.String, primary_key=True),
    sa.Column("kind", sa.String, primary_key=True),
    sa.Column("revision", sa.Uuid, primary_key=True),
    sa.Column("entity", sa.Uuid, nullable=False),
    sa.Column("payload", JSON_DOCUMENT, nullable=False),
)
preferences = sa.Table(
    "platform_preferences",
    metadata,
    sa.Column("project", sa.String(128), primary_key=True),
    sa.Column("settings", JSON_DOCUMENT, nullable=False),
)


def postgres_engine(url: str | sa.URL) -> sa.Engine:
    parsed = sa.make_url(url)
    if parsed.get_backend_name() != "postgresql":
        raise ValueError("Platform metadata requires PostgreSQL.")
    return sa.create_engine(
        parsed.set(drivername="postgresql+psycopg"),
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5},
    )


def migrate(engine: sa.Engine) -> None:
    config = Config()
    config.set_main_option(
        "script_location", str(Path(__file__).with_name("migrations"))
    )
    with write_transaction(engine) as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")


class PlatformStore:
    def __init__(self, engine: sa.Engine, project: str) -> None:
        self.engine = engine
        self.project = project

    def read_preferences(self) -> dict[str, Any]:
        with self.engine.connect() as connection:
            return (
                connection.scalar(
                    sa.select(preferences.c.settings).where(
                        preferences.c.project == self.project
                    )
                )
                or {}
            )

    def update_preferences(self, changes: dict[str, Any]) -> dict[str, Any]:
        if not changes:
            return self.read_preferences()
        statement = upsert(self.engine, preferences).values(
            project=self.project, settings=changes
        )
        statement = statement.on_conflict_do_update(
            index_elements=[preferences.c.project],
            set_={
                "settings": sa.func.json_patch(
                    preferences.c.settings, statement.excluded.settings
                )
                if self.engine.dialect.name == "sqlite"
                else preferences.c.settings.op("||")(statement.excluded.settings)
            },
        ).returning(preferences.c.settings)
        with self.engine.begin() as connection:
            return connection.execute(statement).scalar_one()

    def save(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        entity: UUID | None = None,
        expected: UUID | None = None,
    ) -> dict[str, Any]:
        revision = uuid4()
        with self.engine.begin() as connection:
            if entity is None:
                entity = uuid4()
                connection.execute(
                    entities.insert().values(
                        project=self.project, kind=kind, id=entity, head=revision
                    )
                )
            else:
                result = connection.execute(
                    entities.update()
                    .where(
                        entities.c.project == self.project,
                        entities.c.kind == kind,
                        entities.c.id == entity,
                        entities.c.head == expected if expected else sa.true(),
                    )
                    .values(head=revision)
                    .returning(entities.c.id)
                )
                if result.scalar_one_or_none() is None:
                    if expected is not None:
                        raise PlatformError(
                            "Dataset changed. Reload the latest version.", 409
                        )
                    raise PlatformError("The selected record was not found.", 404)
            connection.execute(
                revisions.insert().values(
                    project=self.project,
                    kind=kind,
                    revision=revision,
                    entity=entity,
                    payload=payload,
                )
            )
        return {**payload, "id": entity, "revision": revision}

    def read(self, kind: str, revision: UUID | str) -> dict[str, Any]:
        if isinstance(revision, str):
            try:
                revision = UUID(revision)
            except ValueError:
                raise PlatformError(
                    "The selected revision was not found.", 404
                ) from None
        with self.engine.connect() as connection:
            row = connection.execute(
                sa.select(
                    revisions.c.entity, revisions.c.revision, revisions.c.payload
                ).where(
                    revisions.c.project == self.project,
                    revisions.c.kind == kind,
                    revisions.c.revision == revision,
                )
            ).one_or_none()
        if row is None:
            raise PlatformError("The selected revision was not found.", 404)
        return {**row.payload, "id": row.entity, "revision": row.revision}

    def revision_ids(self, kind: str, entity: UUID) -> list[UUID]:
        with self.engine.connect() as connection:
            return list(
                connection.scalars(
                    sa.select(revisions.c.revision)
                    .join(
                        entities,
                        sa.and_(
                            entities.c.project == revisions.c.project,
                            entities.c.kind == revisions.c.kind,
                            entities.c.id == revisions.c.entity,
                        ),
                    )
                    .where(
                        revisions.c.project == self.project,
                        revisions.c.kind == kind,
                        revisions.c.entity == entity,
                    )
                    .order_by(
                        (revisions.c.revision == entities.c.head).desc(),
                        revisions.c.revision,
                    )
                )
            )

    def list(self, kind: str) -> list[dict[str, Any]]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                sa.select(revisions.c.entity, revisions.c.revision, revisions.c.payload)
                .join_from(
                    revisions,
                    entities,
                    sa.and_(
                        revisions.c.project == entities.c.project,
                        revisions.c.kind == entities.c.kind,
                        revisions.c.revision == entities.c.head,
                    ),
                )
                .where(revisions.c.project == self.project, revisions.c.kind == kind)
                .order_by(revisions.c.payload["name"].as_string(), revisions.c.entity)
            )
            return [
                {**row.payload, "id": row.entity, "revision": row.revision}
                for row in rows
            ]
