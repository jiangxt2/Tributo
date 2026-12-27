"""Persist platform runs, attempts, and Controller operation intent."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "platform_0002"
down_revision = "platform_0001"


def upgrade() -> None:
    op.create_table(
        "platform_runs",
        sa.Column("project", sa.String(128), primary_key=True),
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("request_key", sa.String(128), nullable=False),
        sa.Column("request_digest", sa.String(64), nullable=False),
        sa.Column(
            "request", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=False
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("project", "request_key"),
    )
    op.create_table(
        "platform_attempts",
        sa.Column("project", sa.String(128), primary_key=True),
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("number", sa.Integer, nullable=False),
        sa.Column("submission_id", sa.String(64), nullable=False),
        sa.Column(
            "execution", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=False
        ),
        sa.Column("state", sa.String(24), nullable=False),
        sa.Column("cancel_requested_at", sa.DateTime(timezone=True)),
        sa.Column("generation", sa.BigInteger, nullable=False, server_default="0"),
        sa.Column("lease_until", sa.DateTime(timezone=True)),
        sa.Column("check_after", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ray_job_id", sa.String(128)),
        sa.Column("diagnostic", sa.Text),
        sa.Column("first_error", sa.Text),
        sa.Column(
            "stages", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=False
        ),
        sa.Column("receipt", sa.JSON().with_variant(JSONB(), "postgresql")),
        sa.ForeignKeyConstraint(
            ("project", "run_id"), ("platform_runs.project", "platform_runs.id")
        ),
        sa.UniqueConstraint("project", "run_id", "number"),
    )


def downgrade() -> None:
    op.drop_table("platform_attempts")
    op.drop_table("platform_runs")
