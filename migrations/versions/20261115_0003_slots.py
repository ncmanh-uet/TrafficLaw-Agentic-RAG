"""Five persistent physical execution slots, independent of chat deletion."""
import sqlalchemy as sa
from alembic import op

revision = "20261115_0003"
down_revision = "20261115_0002"
branch_labels = depends_on = None


def upgrade():
    op.create_table("execution_slots",
    sa.Column("slot_id", sa.SmallInteger, primary_key=True, autoincrement=False),
    sa.Column("run_id", sa.UUID, unique=True),
    sa.Column("claim_token", sa.UUID, unique=True),
    sa.Column("worker_id", sa.UUID),
    sa.Column("lease_until", sa.DateTime(timezone=True)),
    sa.CheckConstraint("slot_id BETWEEN 1 AND 5", name=op.f("ck_execution_slots_slot_range")),
    sa.CheckConstraint("num_nonnulls(run_id, claim_token, worker_id, lease_until) IN (0, 4)", name=op.f("ck_execution_slots_occupancy")),
    schema="trafficrag")
    op.execute("INSERT INTO trafficrag.execution_slots(slot_id) SELECT generate_series(1,5)")
    op.execute("ALTER TABLE trafficrag.execution_slots ENABLE ROW LEVEL SECURITY")


def downgrade():
    op.drop_table("execution_slots", schema="trafficrag")
