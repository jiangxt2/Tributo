"""Keep a bounded sanitized progress snapshot per attempt."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "platform_0006"
down_revision = "platform_0005"


def upgrade() -> None:
    op.add_column(
        "platform_attempts",
        sa.Column(
            "monitor", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=True
        ),
    )


def downgrade() -> None:
    op.drop_column("platform_attempts", "monitor")
