"""Persist an ordered, project and attempt scoped event stream."""

import sqlalchemy as sa
from alembic import op

revision = "platform_0008"
down_revision = "platform_0007"


def upgrade() -> None:
    op.create_table(
        "platform_attempt_events",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("project", sa.String(128), nullable=False),
        sa.Column("attempt_id", sa.Uuid(), nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("observed", sa.Boolean(), nullable=False),
        sa.Column("level", sa.String(12), nullable=False),
        sa.Column("component", sa.String(20), nullable=False),
        sa.Column("phase", sa.String(40), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["project", "attempt_id"],
            ["platform_attempts.project", "platform_attempts.id"],
        ),
    )
    op.create_index(
        "ix_attempt_events_cursor",
        "platform_attempt_events",
        ["project", "attempt_id", "id"],
    )


def downgrade() -> None:
    op.drop_table("platform_attempt_events")
