"""Persist execution reservations and first-question title eligibility."""
from alembic import op
import sqlalchemy as sa

revision = "20261115_0002"
down_revision = "20261115_0001"
branch_labels = depends_on = None


def upgrade():
    op.add_column("runs", sa.Column("claim_token", sa.UUID()), schema="trafficrag")
    op.add_column("conversations", sa.Column("auto_title", sa.Boolean(), nullable=False,
                                            server_default=sa.false()), schema="trafficrag")


def downgrade():
    op.drop_column("conversations", "auto_title", schema="trafficrag")
    op.drop_column("runs", "claim_token", schema="trafficrag")
