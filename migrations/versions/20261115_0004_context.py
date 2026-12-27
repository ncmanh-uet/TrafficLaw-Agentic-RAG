"""Internal query resolution metadata."""
from alembic import op
import sqlalchemy as sa

revision = "20261115_0004"
down_revision = "20261115_0003"
branch_labels = depends_on = None


def upgrade():
    op.add_column("runs", sa.Column("resolved_query", sa.Text()), schema="trafficrag")
    op.add_column("runs", sa.Column("rewrite_version", sa.String(32)), schema="trafficrag")


def downgrade():
    op.drop_column("runs", "rewrite_version", schema="trafficrag")
    op.drop_column("runs", "resolved_query", schema="trafficrag")
