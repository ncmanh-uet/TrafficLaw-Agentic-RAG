"""Retain the last cursor after deleting an expired event sequence."""
from alembic import op
import sqlalchemy as sa

revision = "20261115_0005"
down_revision = "20261115_0004"
branch_labels = depends_on = None


def upgrade():
    op.add_column("runs", sa.Column("purged_event_id", sa.BigInteger()), schema="trafficrag")


def downgrade():
    op.drop_column("runs", "purged_event_id", schema="trafficrag")
