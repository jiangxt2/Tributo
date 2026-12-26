"""Store Studio preferences for each platform project."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "platform_0005"
down_revision = "platform_0004"


def upgrade() -> None:
    op.create_table(
        "platform_preferences",
        sa.Column("project", sa.String(128), primary_key=True),
        sa.Column(
            "settings", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=False
        ),
    )


def downgrade() -> None:
    op.drop_table("platform_preferences")
