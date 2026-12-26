"""Persist verified model versions and mutable aliases."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "platform_0004"
down_revision = "platform_0003"


def upgrade() -> None:
    op.create_table(
        "platform_model_versions",
        sa.Column("project", sa.String(128), primary_key=True),
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("attempt_id", sa.Uuid(), nullable=False),
        sa.Column(
            "details", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=False
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ("project", "attempt_id"),
            ("platform_attempts.project", "platform_attempts.id"),
        ),
        sa.UniqueConstraint("project", "attempt_id"),
    )
    op.create_table(
        "platform_model_aliases",
        sa.Column("project", sa.String(128), primary_key=True),
        sa.Column("name", sa.String(128), primary_key=True),
        sa.Column("version_id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ("project", "version_id"),
            ("platform_model_versions.project", "platform_model_versions.id"),
        ),
    )


def downgrade() -> None:
    op.drop_table("platform_model_aliases")
    op.drop_table("platform_model_versions")
