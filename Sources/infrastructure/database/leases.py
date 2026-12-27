"""PostgreSQL arbitration. All lease comparisons use the database clock."""
from datetime import timedelta

import sqlalchemy as sa

from Sources.application.run_models import RunOperationError
from .history import uid, run_snapshot
from .events import transition
from .tables import execution_slots as slots, runs, messages

FREE = dict(run_id=None, worker_id=None, claim_token=None, lease_until=None)

# Recheck expiry under the slot lock. A concurrent renewal either wins before
# reclamation or affects zero rows. A deleted chat has no logical run to update.
class Leases:
    def _deadline(self):
        return sa.func.clock_timestamp() + timedelta(seconds=self.settings.lease_timeout_seconds)

    def _owned_slot(self, claim):
        return sa.and_(slots.c.run_id == uid(claim.run_id), slots.c.worker_id == self.worker_id,
                       slots.c.claim_token == uid(claim.token))

    async def recover(self):
        await self._call(self._recover, self.worker_id)

    def _recover(self, db, _):
        db.execute(sa.text("SELECT pg_advisory_xact_lock(84201503)"))
        # Separate statements so recovery sees slots freed in this transaction.
        db.execute(slots.update().where(slots.c.lease_until <= sa.func.clock_timestamp()).values(**FREE))
        self._expire(db)

    def _expire(self, db, owner=None):
        cutoff = sa.func.clock_timestamp() - timedelta(seconds=self.settings.queue_timeout_seconds)
        lost = ~sa.exists(sa.select(slots.c.slot_id).where(
            slots.c.run_id == runs.c.id, slots.c.claim_token == runs.c.claim_token))
        condition = sa.and_(runs.c.status == "queued", runs.c.created_at <= cutoff)
        if owner is None:
            condition = sa.or_(condition, sa.and_(runs.c.status == "running", lost))
        else:
            condition = sa.and_(condition, runs.c.owner_id == owner)
        code = sa.case((runs.c.status == "queued", "QUEUE_TIMEOUT"), else_="INTERRUPTED")
        expired = db.execute(runs.update().where(condition).values(
            status="failed", finished_at=sa.func.clock_timestamp(), claim_token=None,
            error_retryable=runs.c.status == "running", error_code=code, stop_reason=code,
            progress=None).returning(runs)).mappings().all()
        for row in expired:
            db.execute(messages.update().where(messages.c.id == row.assistant_message_id).values(status="failed"))
            transition(db, row)

    async def heartbeat(self, claim):
        return await self._call(self._renew, claim.owner_id, claim)

    def _renew(self, db, _, claim):
        return bool(db.scalar(slots.update().where(self._owned_slot(claim),
            slots.c.lease_until > sa.func.clock_timestamp()).values(
            lease_until=self._deadline()).returning(slots.c.slot_id)))

    async def is_running(self, claim):
        return await self._call(self._is_running, claim.owner_id, claim)

    def _is_running(self, db, owner, claim):
        return bool(db.scalar(sa.select(runs.c.id).where(
            runs.c.id == uid(claim.run_id), runs.c.owner_id == owner,
            runs.c.claim_token == uid(claim.token), runs.c.status == "running")))

    async def release(self, claim):
        await self._call(self._release, claim.owner_id, claim)

    def _release(self, db, _, claim):
        db.execute(slots.update().where(self._owned_slot(claim)).values(**FREE))

    async def start_run(self, claim):
        return await self._call(self._start, claim.owner_id, claim)

    def _start(self, db, owner, claim):
        db.execute(sa.text("SELECT pg_advisory_xact_lock(84201503)"))
        row = self._locked_run(db, owner, uid(claim.run_id))
        if row.status == "cancelled":
            return run_snapshot(db, row)
        if row.claim_token != uid(claim.token) or row.status != "queued":
            raise RunOperationError("RUN_NOT_EXECUTABLE")
        # Only runs with an open execution request participate in the direct queue.
        cutoff = sa.func.clock_timestamp() - timedelta(seconds=self.settings.queue_timeout_seconds)
        head = db.scalar(sa.select(runs.c.id).where(runs.c.status == "queued",
            runs.c.claim_token.is_not(None), runs.c.created_at > cutoff)
            .order_by(runs.c.created_at, runs.c.id).limit(1))
        if head != row.id:
            return None
        free = sa.select(slots.c.slot_id).where(slots.c.run_id.is_(None),
            slots.c.slot_id <= self.settings.max_active_runs).order_by(
            slots.c.slot_id).limit(1).with_for_update().scalar_subquery()
        allocated = db.scalar(slots.update().where(slots.c.slot_id == free).values(
            worker_id=self.worker_id, claim_token=row.claim_token, run_id=row.id,
            lease_until=self._deadline()).returning(slots.c.slot_id))
        if not allocated:
            return None
        result = self._transition(db, owner, claim, "running", None, None, locked=row)
        if result.status != "running":
            self._release(db, owner, claim)
        return result
