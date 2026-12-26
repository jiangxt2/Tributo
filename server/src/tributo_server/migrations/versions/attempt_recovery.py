"""Persist Ray submission observations and result confirmation deadlines."""

import sqlalchemy as sa
from alembic import op

revision = "platform_0003"
down_revision = "platform_0002"


def upgrade() -> None:
    op.add_column(
        "platform_attempts",
        sa.Column(
            "submission_confirmed",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )
    op.add_column(
        "platform_attempts",
        sa.Column(
            "recovery_submitted",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )
    op.add_column(
        "platform_attempts", sa.Column("result_deadline", sa.DateTime(timezone=True))
    )
    op.execute(
        "UPDATE platform_attempts SET submission_confirmed = true "
        "WHERE state IN ('queued', 'running', 'confirming', 'result_unconfirmed', 'succeeded')"
    )
    deadline = (
        "datetime('now', '+120 seconds')"
        if op.get_bind().dialect.name == "sqlite"
        else "CURRENT_TIMESTAMP + INTERVAL '120 seconds'"
    )
    op.execute(
        f"UPDATE platform_attempts SET result_deadline = {deadline} WHERE state = 'confirming'"
    )


def downgrade() -> None:
    op.drop_column("platform_attempts", "result_deadline")
    op.drop_column("platform_attempts", "recovery_submitted")
    op.drop_column("platform_attempts", "submission_confirmed")
