"""Append-only project metadata backed by the shared platform migration chain."""

from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.dialects.postgresql import JSONB

from .tributo_platform_worker.contracts import PlatformError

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
    sa.Column("payload", JSONB, nullable=False),
)


def postgres_engine(url: str) -> sa.Engine:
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
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")


class PlatformStore:
    def __init__(self, engine: sa.Engine, project: str) -> None:
        self.engine = engine
        self.project = project

    def save(
        self, kind: str, payload: dict[str, Any], *, entity: UUID | None = None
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
                    )
                    .values(head=revision)
                    .returning(entities.c.id)
                )
                if result.scalar_one_or_none() is None:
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

    def read(self, kind: str, revision: UUID) -> dict[str, Any]:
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
                .order_by(revisions.c.payload["name"].astext, revisions.c.entity)
            )
            return [
                {**row.payload, "id": row.entity, "revision": row.revision}
                for row in rows
            ]
