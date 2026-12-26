"""Create project-scoped platform metadata."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "platform_0001"
down_revision = None


def upgrade() -> None:
    op.create_table(
        "platform_entities",
        sa.Column("project", sa.String(128), primary_key=True),
        sa.Column("kind", sa.String(20), primary_key=True),
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("head", sa.Uuid(), nullable=False),
    )
    op.create_table(
        "platform_revisions",
        sa.Column("project", sa.String(128), primary_key=True),
        sa.Column("kind", sa.String(20), primary_key=True),
        sa.Column("revision", sa.Uuid(), primary_key=True),
        sa.Column("entity", sa.Uuid(), nullable=False),
        sa.Column(
            "payload", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["project", "kind", "entity"],
            [
                "platform_entities.project",
                "platform_entities.kind",
                "platform_entities.id",
            ],
        ),
    )


def downgrade() -> None:
    op.drop_table("platform_revisions")
    op.drop_table("platform_entities")
