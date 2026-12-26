"""Keep one timestamped check per connection revision."""

import sqlalchemy as sa
from alembic import op

revision = "platform_0007"
down_revision = "platform_0006"


def upgrade() -> None:
    op.create_table(
        "platform_connection_checks",
        sa.Column("project", sa.String(128), primary_key=True),
        sa.Column("revision", sa.Uuid(), primary_key=True),
        sa.Column("pending", sa.Boolean(), primary_key=True),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("passed", sa.Boolean(), nullable=False),
        sa.Column("checked_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("platform_connection_checks")
