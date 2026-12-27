"""Offline physical slot lifetime and shutdown checks."""
import asyncio
from threading import Event
from unittest import IsolatedAsyncioTestCase
from uuid import uuid4

from Sources.application.run_executor import RunExecutor
from Sources.application.run_models import RunOperationError
from Sources.application.settings import Settings
from test.fixtures.health_service import FakeHealthService
from test.fixtures.repository import FixtureRepository


class Agent(FakeHealthService):
    def ask(self, query):
        self.started.set()
        self.release.wait(6)
        return super().ask(query)


class TrackingRepository(FixtureRepository):
    def __init__(self, config):
        super().__init__(config)
        self.beats = 0
        self.released = Event()

    async def heartbeat(self, claim):
        self.beats += 1
        return True

    async def release(self, claim):
        self.released.set()


class ExecutionTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.cfg = Settings(app_env="test", run_timeout_seconds=1, lease_heartbeat_seconds=1,
                            shutdown_grace_seconds=1)
        self.repo = TrackingRepository(self.cfg)
        self.agent = Agent()
        self.executor = RunExecutor(self.agent, self.repo, self.cfg)
        chat = await self.repo.create_conversation("owner", None)
        run = await self.repo.create_run("owner", chat.id, "fixture", str(uuid4()))
        self.run = run.id

    async def asyncTearDown(self):
        self.agent.release.set()
        await self.executor.aclose()
        await self.executor.drain()

    async def test_cancel_interrupts_async_rewrite(self):
        entered = asyncio.Event()
        stopped = asyncio.Event()

        async def rewrite(query, history):
            entered.set()
            try:
                await asyncio.sleep(60)
            finally:
                stopped.set()

        self.executor._rewriter.resolve = rewrite
        job = asyncio.create_task(self.executor.execute_run(self.run, owner_id="owner"))
        await asyncio.wait_for(entered.wait(), 2)
        result = await self.executor.cancel("owner", self.run)
        self.assertEqual(result.status, "cancelled")
        self.assertEqual((await asyncio.wait_for(job, 2)).status, "cancelled")
        self.assertTrue(stopped.is_set())
        self.assertFalse(self.agent.started.is_set())

    async def test_cancel_while_waiting_for_slot(self):
        self.cfg.queue_timeout_seconds = 5
        await self.executor._slots.acquire()
        for _ in range(self.cfg.max_active_runs-1):
            await self.executor._slots.acquire()
        job = asyncio.create_task(self.executor.execute_run(self.run, owner_id="owner"))
        await asyncio.sleep(.05)
        await self.executor.cancel("owner", self.run)
        self.executor._slots.release()
        self.assertEqual((await asyncio.wait_for(job, 2)).status, "cancelled")
        self.assertFalse(self.agent.started.is_set())

    async def test_timeout_keeps_lease_until_physical_return(self):
        result = await self.executor.execute_run(self.run, owner_id="owner")
        self.assertEqual(result.stop_reason, "TIMEOUT")
        self.assertEqual((await self.executor.cancel("owner", self.run)).stop_reason, "TIMEOUT")
        await asyncio.sleep(1.2)
        self.assertGreaterEqual(self.repo.beats, 2)
        self.assertFalse(self.repo.released.is_set())
        self.agent.release.set()
        await self.executor.drain()
        self.assertTrue(self.repo.released.is_set())
        self.assertEqual((await self.repo.get_run("owner", self.run)).stop_reason, "TIMEOUT")

    async def test_close_interrupts_then_rejects_work(self):
        self.cfg.run_timeout_seconds = 10
        job = asyncio.create_task(self.executor.execute_run(self.run, owner_id="owner"))
        self.assertTrue(await asyncio.to_thread(self.agent.started.wait, 2))
        await asyncio.wait_for(self.executor.aclose(), 2)
        self.assertFalse(self.repo.released.is_set())
        with self.assertRaises(RunOperationError) as error:
            await self.executor.execute_run(self.run, owner_id="owner")
        self.assertEqual(error.exception.code, "SERVICE_UNAVAILABLE")
        self.agent.release.set()
        self.assertEqual((await job).stop_reason, "INTERRUPTED")
