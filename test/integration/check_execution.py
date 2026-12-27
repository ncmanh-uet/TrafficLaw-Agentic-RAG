"""Opt-in two-worker Supabase acceptance. Never calls a model."""
import asyncio
from pathlib import Path
import json
from threading import Event, Lock
import traceback
from uuid import UUID, uuid4

import sqlalchemy as sa

from Sources.application.run_executor import RunExecutor
from Sources.application.run_models import RunOperationError
from Sources.application.settings import load_settings
from Sources.infrastructure.database.repository import PostgresRunRepository
from Sources.infrastructure.database.tables import users, execution_slots as slots
from test.fixtures.health_service import FakeHealthService


class BlockingAgent(FakeHealthService):
    def __init__(self):
        super().__init__()
        self.gates = {str(i): Event() for i in range(9)}
        self.order = []
        self.lock = Lock()

    def ask(self, query):
        with self.lock:
            self.order.append(query)
        if not self.gates[query].wait(180):
            raise TimeoutError
        return super().ask(query)


async def until(predicate, tasks):
    for _ in range(900):
        for task in tasks:
            if task.done() and task.exception():
                raise task.exception()
        if predicate():
            return
        await asyncio.sleep(.1)
    raise TimeoutError


async def check():
    settings = load_settings(env_file=".env").model_copy(update=dict(
        app_env="test", lease_heartbeat_seconds=2, shutdown_grace_seconds=1,
        run_timeout_seconds=150, queue_timeout_seconds=300))
    a, b = [PostgresRunRepository(settings) for _ in range(2)]
    agent = BlockingAgent()
    executors = [RunExecutor(agent, repo, settings) for repo in (a, b)]
    owners = [uuid4() for _ in range(9)]
    jobs = []
    records = []
    async def create(i):
        owner = str(owners[i])
        chat = await a.create_conversation(owner, None)
        run = await a.create_run(owner, chat.id, str(i), str(uuid4()))
        return owner, run.id

    def launch(i, worker):
        task = asyncio.create_task(executors[worker].execute_run(records[i][1], owner_id=records[i][0]))
        jobs.append(task)
        return task

    def read_slots(db, _, ids):
        return dict(db.execute(sa.select(slots.c.run_id, slots.c.lease_until)
                    .where(slots.c.run_id.in_(ids))).all())

    try:
        records = list(await asyncio.gather(*(create(i) for i in range(5))))
        print("created five", flush=True)
        for i in range(5):
            launch(i, i % 2)
        await until(lambda: len(agent.order) == 5, jobs)
        ids = [UUID(r) for _, r in records]
        before = await a._call(read_slots, records[0][0], ids)
        assert len(before) == 5
        try:
            await executors[1].execute_run(records[0][1], owner_id=records[0][0])
        except RunOperationError as exc:
            assert exc.code == "RUN_ALREADY_RUNNING"
        else:
            raise AssertionError
        records.append(await create(5))
        records.append(await create(6))
        launch(5, 1)
        launch(6, 0)
        await asyncio.sleep(6)
        after = await b._call(read_slots, records[0][0], ids)
        assert len(agent.order) == 5 and all(after[k] > v for k,v in before.items())
        print("five active, renewals and contention passed", flush=True)
        agent.gates["0"].set()
        await until(lambda: len(agent.order) >= 6, jobs)
        assert agent.order[5] == "5"
        agent.gates["5"].set()
        await until(lambda: len(agent.order) == 7, jobs)
        assert agent.order[6] == "6"
        for i in range(7):
            agent.gates[str(i)].set()
        assert all(r.status == "completed" for r in await asyncio.gather(*jobs))
        print("FIFO passed", flush=True)
        owner, run = await create(7)
        race = await asyncio.gather(a.reserve_execution(owner, run), b.reserve_execution(owner, run),
                                    return_exceptions=True)
        assert sum(isinstance(x, RunOperationError) and x.code=="RUN_ALREADY_RUNNING" for x in race)==1
        idx = next(i for i,x in enumerate(race) if not isinstance(x, Exception))
        claim, repo = race[idx], (a,b)[idx]
        assert (await repo.start_run(claim)).status == "running"
        def expire(db, _):
            db.execute(slots.update().where(repo._owned_slot(claim)).values(
                lease_until=sa.func.clock_timestamp()-sa.text("interval '1 second'")))
        await repo._call(expire, owner)
        restarted = PostgresRunRepository(settings)
        try:
            await restarted.recover()
            assert (await restarted.get_run(owner, run)).error.code == "INTERRUPTED"
            assert not await repo.heartbeat(claim)
            try:
                await repo.finish_run(claim, FakeHealthService().ask("late"))
            except RunOperationError as exc:
                assert exc.code == "RUN_NOT_EXECUTABLE"
            else:
                raise AssertionError
        finally:
            await restarted.aclose()
        print("restart and fencing passed", flush=True)
        records.append((owner,run))
        records.append(await create(8))
        task = launch(8, 0)
        await until(lambda: "8" in agent.order, jobs)
        await executors[0].aclose()
        assert (await b.get_run(*records[8])).error.code == "INTERRUPTED"
        agent.gates["8"].set()
        assert (await task).status == "failed"
    finally:
        for gate in agent.gates.values():
            gate.set()
        await asyncio.gather(*jobs, return_exceptions=True)
        for executor in executors:
            await executor.aclose()
            await executor.drain()
        def cleanup(db, _):
            from Sources.infrastructure.database.leases import FREE
            db.execute(slots.update().where(slots.c.worker_id.in_([a.worker_id,b.worker_id])).values(**FREE))
            db.execute(users.delete().where(users.c.id.in_(owners)))
            assert not db.scalar(sa.select(sa.func.count()).select_from(users).where(users.c.id.in_(owners)))
        await a._call(cleanup, str(owners[0]))
        await a.aclose()
        await b.aclose()
    report = dict(status="passed", workers=2, concurrent=5, waiting_order=[6,7],
                  checks=["heartbeat","duplicate dispatch","claim race","expiry","restart",
                          "stale write rejected","shutdown","fixture cleanup"])
    Path("reports/database/P2-03-execution.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report)


if __name__ == "__main__":
    try:
        asyncio.run(check())
    except Exception as exc:
        print(type(exc).__name__, getattr(exc,"code",None),
              [(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
