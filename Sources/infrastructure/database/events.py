"""Append public events inside the transaction owning the run row lock."""
import sqlalchemy as sa

from Sources.application.run_models import EventPage, RunEvent, RunOperationError
from .history import ACTIVE, required, run_snapshot, latest_id, uid
from .tables import runs, run_events

STAGES = {
    "preparing": "Đang chuẩn bị câu hỏi",
    "retrieving": "Đang tìm văn bản pháp luật",
    "searching_web": "Đang tìm thêm thông tin trên web",
    "verifying": "Đang kiểm tra căn cứ pháp luật",
    "generating": "Đang soạn câu trả lời",
}


def append(db, run_id, number, kind, data):
    db.execute(run_events.insert().values(run_id=run_id, event_id=number,
                                          event_type=kind, data=data))


def progress(db, row, code):
    if code not in STAGES:
        return
    number = latest_id(db, row.id)
    if number is None:
        return
    now = db.scalar(sa.select(sa.func.clock_timestamp()))
    value = dict(code=code, message=STAGES[code], updated_at=now.isoformat())
    db.execute(runs.update().where(runs.c.id == row.id).values(progress=value))
    append(db, row.id, number + 1, "run.progress", {"progress": value})


def transition(db, row):
    number = latest_id(db, row.id)
    if row.status == "queued":
        append(db, row.id, 1, "run.queued", {"status": "queued"})
    elif number is None:
        return run_snapshot(db, row)
    elif row.status == "running":
        append(db, row.id, number + 1, "run.started",
               {"status": "running", "started_at": row.started_at.isoformat()})
        progress(db, row, "preparing")
        row = db.execute(sa.select(runs).where(runs.c.id == row.id)).mappings().one()
    else:
        snapshot = run_snapshot(db, row)
        if row.status == "completed":
            number += 1
            append(db, row.id, number, "answer.final", {"message": snapshot.result.model_dump(mode="json")})
        snapshot = snapshot.model_copy(update={"latest_event_id": str(number + 1)})
        append(db, row.id, number + 1, "run." + row.status, {"run": snapshot.model_dump(mode="json")})
        return snapshot
    return run_snapshot(db, row)


class EventReader:
    async def read_events(self, owner_id, run_id, after):
        return await self._call(self._read_events, owner_id, uid(run_id), after)

    def _read_events(self, db, owner, run, after):
        row = required(db.execute(sa.select(runs.c.status, runs.c.purged_event_id).where(
            runs.c.owner_id == owner, runs.c.id == run).with_for_update(read=True)).first())
        latest = row.purged_event_id or latest_id(db, run)
        if after > (latest or 0):
            raise RunOperationError("INVALID_EVENT_CURSOR")
        if row.purged_event_id or (latest is None and row.status not in ACTIVE):
            raise RunOperationError("EVENT_CURSOR_EXPIRED", {
                "snapshot_url": f"/api/v1/runs/{run}",
                "latest_event_id": str(latest) if latest else None})
        rows = db.execute(sa.select(run_events).where(
            run_events.c.run_id == run, run_events.c.event_id > after
        ).order_by(run_events.c.event_id).limit(50)).mappings()
        batch = tuple(RunEvent(r.event_id, r.event_type, r.occurred_at, r.data, r.schema_version)
                      for r in rows)
        terminal = row.status not in ACTIVE and (not batch or batch[-1].event_id == latest)
        return EventPage(batch, terminal)

    async def purge_events(self):
        await self._call(self._purge_events, self.worker_id)

    def _purge_events(self, db, _):
        # Lock each run before removing its complete sequence, including answer.final.
        expired = db.execute(sa.select(runs.c.id).where(
            runs.c.finished_at <= sa.func.clock_timestamp() - sa.text("interval '7 days'"),
            runs.c.purged_event_id.is_(None),
            sa.exists(sa.select(run_events.c.run_id).where(run_events.c.run_id == runs.c.id))
        ).with_for_update(skip_locked=True)).scalars().all()
        for run in expired:
            last = latest_id(db, run)
            db.execute(runs.update().where(runs.c.id == run).values(purged_event_id=last))
            db.execute(run_events.delete().where(run_events.c.run_id == run))
