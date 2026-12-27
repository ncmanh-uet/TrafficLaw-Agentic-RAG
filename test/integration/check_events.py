"""Opt-in PostgreSQL checks. All committed fixtures have dedicated owners."""
import asyncio
from pathlib import Path
from threading import Barrier
from unittest.mock import patch
from uuid import UUID, uuid4
import json

import sqlalchemy as sa

from Sources.application.context import Resolution
from Sources.application.run_executor import RunExecutor
from Sources.application.settings import load_settings
from Sources.infrastructure.database import events
from Sources.infrastructure.database.repository import PostgresRunRepository
from Sources.infrastructure.database.tables import users, runs, run_events, execution_slots
from Sources.progress import notify
from test.unit.test_api import FakeService


class Agent(FakeService):
    def __init__(self):
        super().__init__()
        self.pair_barrier = Barrier(2, timeout=30)

    def ask(self, query):
        notify("retrieving")
        if query in ("alpha", "beta"):
            self.pair_barrier.wait()
        if query == "alpha":
            notify("verifying")
            notify("generating")
            notify("searching_web")
            notify("verifying")
        if query == "error":
            raise ValueError("sensitive draft")
        notify("generating")
        return super().ask(query)


async def main():
    cfg = load_settings(env_file=".env").model_copy(update={"app_env":"test", "queue_timeout_seconds":300})
    repo = PostgresRunRepository(cfg)
    service = Agent()
    executor = RunExecutor(service, repo, cfg)
    owners = [uuid4() for _ in range(8)]
    checks = []

    async def create(index, query):
        owner = str(owners[index])
        chat = await repo.create_conversation(owner, None)
        run = await repo.create_run(owner, chat.id, query, str(uuid4()))
        assert run.latest_event_id == "1"
        return owner, run.id

    async def execute(pair):
        return await executor.execute_run(pair[1], owner_id=pair[0])

    def read(db, owner, run):
        return db.execute(sa.select(run_events).join(runs, runs.c.id == run_events.c.run_id)
                          .where(runs.c.owner_id == owner, runs.c.id == UUID(run))
                          .order_by(run_events.c.event_id)).mappings().all()

    async def inspect(pair, expected):
        rows = await repo._call(read, *pair)
        assert [r.event_id for r in rows] == list(range(1, len(rows)+1))
        assert [r.event_type for r in rows] == expected
        snapshot = await repo.get_run(*pair)
        assert rows[-1].data["run"] == snapshot.model_dump(mode="json")
        assert snapshot.latest_event_id == str(len(rows)) and snapshot.progress is None
        if snapshot.status == "completed":
            assert rows[-2].data["message"] == snapshot.result.model_dump(mode="json")
        return rows

    def fail_write(db, run_id, number, kind, data):
        if kind == "run.progress" and data["progress"]["code"] == "retrieving":
            raise sa.exc.OperationalError(None, None, Exception("fixture"))
        return original(db, run_id, number, kind, data)

    queued = ["run.queued", "run.started", "run.progress"]
    final = ["answer.final", "run.completed"]
    original = events.append
    try:
        pairs = await asyncio.gather(*(create(i, q) for i,q in enumerate(
            ["alpha","beta","Còn xe máy thì sao?","error","slow","lease","queue","rollback"])))
        await asyncio.gather(*(execute(pair) for pair in pairs[:2]))
        print("Concurrent runs complete", flush=True)
        for pair, codes in zip(pairs, [
            ["preparing","retrieving","verifying","generating","searching_web","verifying","generating"],
            ["preparing","retrieving","generating"]]):
            rows = await inspect(pair, queued[:2]+["run.progress"]*len(codes)+final)
            assert [r.data["progress"]["code"] for r in rows[2:-2]] == codes
            assert rows[-2].data["message"]["sources"][0]["document_id"] == rows[-2].data["message"]["content"].split()[0]
        checks.extend(["concurrent isolation","ordered recovery","final sources"])
        assert (await execute(pairs[2])).answer_status == "clarification_required"
        await inspect(pairs[2], queued+final)
        checks.append("clarification")
        with patch.object(events, "append", fail_write):
            await execute(pairs[3])
        rows = await inspect(pairs[3], queued+["run.failed"])
        assert "sensitive" not in str(rows)
        checks.append("progress failure and sanitized error")
        claim = await repo.reserve_execution(*pairs[4])
        await repo.start_run(claim)
        await repo.record_resolution(claim, Resolution("slow"))
        await repo.fail_run(claim, "TIMEOUT")
        repo.record_progress(claim, "generating")
        await repo.finish_run(claim, service.ask("late"))
        await repo.release(claim)
        await inspect(pairs[4], queued+["run.failed"])
        checks.append("timeout and late callback")
        print("Timeout and late callback complete", flush=True)
        claim = await repo.reserve_execution(*pairs[5])
        await repo.start_run(claim)
        def expire(db, owner):
            db.execute(execution_slots.update().where(repo._owned_slot(claim)).values(
                lease_until=sa.func.now()-sa.text("interval '1 second'")))
            db.execute(runs.update().where(runs.c.id == UUID(pairs[6][1]), runs.c.owner_id == owners[6])
                       .values(created_at=sa.func.now()-sa.text("interval '1 hour'")))
        await repo._call(expire, pairs[5][0])
        await repo.recover()
        await repo.recover()
        await inspect(pairs[5], queued+["run.failed"])
        await inspect(pairs[6], ["run.queued","run.failed"])
        checks.extend(["lease expiry","queue expiry","single terminal"])
        claim = await repo.reserve_execution(*pairs[7])
        await repo.start_run(claim)
        def fail_terminal(db, run_id, number, kind, data):
            if kind == "run.completed":
                raise sa.exc.OperationalError(None, None, Exception("fixture"))
            return original(db, run_id, number, kind, data)
        with patch.object(events, "append", fail_terminal):
            try:
                await repo.finish_run(claim, service.ask("rollback"))
            except Exception as exc:
                assert exc.code == "SERVICE_UNAVAILABLE"
            else:
                raise AssertionError
        snapshot = await repo.get_run(*pairs[7])
        assert snapshot.status == "running" and snapshot.latest_event_id == "3"
        await repo.finish_run(claim, service.ask("rollback"))
        await repo.release(claim)
        await inspect(pairs[7], queued+final)
        checks.append("terminal rollback")
        print("Terminal rollback complete", flush=True)
    finally:
        await executor.aclose()
        await executor.drain()
        def cleanup(db, owner):
            db.execute(execution_slots.update().where(execution_slots.c.worker_id == repo.worker_id)
                       .values(run_id=None, worker_id=None, lease_until=None, claim_token=None))
            db.execute(users.delete().where(users.c.id.in_(owners)))
            assert not db.scalar(sa.select(sa.func.count()).select_from(users).where(users.c.id.in_(owners)))
        await repo._call(cleanup, str(owners[0]))
        await repo.aclose()
    report = dict(status="passed", checks=checks, fixture_cleanup=True)
    Path("reports/database/P3-01-events.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    asyncio.run(main())
