"""Bounded direct execution; thread completion, not HTTP timeout, frees capacity."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import logging
from typing import Protocol
from threading import Event

from Sources.progress import progress_callback, stop_signal

from .context import QueryRewriter
from .run_models import RunOperationError, RunSnapshot
from .run_repository import RunRepository
from .schemas import AgentResult
from .settings import Settings

LOGGER = logging.getLogger(__name__)


class AnswerService(Protocol):
    def ask(self, query: str) -> AgentResult: ...
    async def aclose(self) -> None: ...


class RunExecutor:
    def __init__(self, service: AnswerService, repository: RunRepository, settings: Settings):
        self._service = service
        self._repository = repository
        self._settings = settings
        self._rewriter = QueryRewriter(settings.anthropic_api_key.get_secret_value()
                                      if settings.anthropic_api_key else None)
        self._pool = ThreadPoolExecutor(max_workers=settings.max_active_runs, thread_name_prefix="traffic-agent")
        self._slots = asyncio.BoundedSemaphore(settings.max_active_runs)
        self._jobs = {}
        self._signals = {}
        self._rewrites = {}
        self._closing = False

    def _stop(self, run_id):
        signal = self._signals.get(run_id)
        if signal is not None:
            signal.set()
        rewrite = self._rewrites.get(run_id)
        if rewrite is not None:
            rewrite.cancel()

    async def cancel(self, owner_id, run_id):
        snapshot = await self._repository.cancel_run(owner_id, run_id)
        if snapshot.status == "cancelled":
            self._stop(snapshot.id)
        return snapshot

    async def _heartbeat(self, claim):
        while True:
            await asyncio.sleep(self._settings.lease_heartbeat_seconds)
            try:
                if not await self._repository.heartbeat(claim):
                    self._stop(claim.run_id)
                    return
                if not await self._repository.is_running(claim):
                    self._stop(claim.run_id)
            except RunOperationError:
                LOGGER.warning("Lease renewal unavailable")

    def _ask(self, claim, query, signal):
        def report(code):
            try:
                self._repository.record_progress(claim, code)
            except Exception as exc:
                LOGGER.warning("Progress write failed (%s)", type(exc).__name__)

        token = progress_callback.set(report)
        stop_token = stop_signal.set(signal)
        try:
            return self._service.ask(query)
        finally:
            stop_signal.reset(stop_token)
            progress_callback.reset(token)

    async def _settle(self, claim):
        future = None
        heartbeat = asyncio.create_task(self._heartbeat(claim))
        try:
            try:
                signal = self._signals[claim.run_id]
                if signal.is_set():
                    return await self._repository.get_run(claim.owner_id, claim.run_id)
                rewrite = asyncio.create_task(self._rewriter.resolve(claim.query, claim.history))
                self._rewrites[claim.run_id] = rewrite
                try:
                    resolution = await rewrite
                except asyncio.CancelledError:
                    if not signal.is_set():
                        raise
                    return await self._repository.get_run(claim.owner_id, claim.run_id)
                finally:
                    self._rewrites.pop(claim.run_id, None)
                if not await self._repository.record_resolution(claim, resolution):
                    return await self._repository.get_run(claim.owner_id, claim.run_id)
                if signal.is_set():
                    return await self._repository.get_run(claim.owner_id, claim.run_id)
                if resolution.result is not None:
                    if resolution.result.status == "failed":
                        return await self._repository.fail_run(claim, "REWRITE_FAILED")
                    result = resolution.result
                else:
                    future = asyncio.wrap_future(self._pool.submit(self._ask, claim, resolution.query, signal))
                    result = await asyncio.shield(future)
            except RunOperationError:
                raise
            except Exception as exc:
                LOGGER.warning("Run worker failed (%s)", type(exc).__name__)
                return await self._repository.fail_run(claim, "INTERNAL_ERROR")
            return await self._repository.finish_run(claim, result)
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)
            try:
                # Event loop teardown can cancel settlement before a synchronous
                # worker exits. Leave its lease to expire instead of freeing early.
                if future is None or future.done():
                    await self._repository.release(claim)
            finally:
                self._slots.release()

    def _done(self, task):
        claim = self._jobs.pop(task, None)
        if claim is not None:
            self._signals.pop(claim.run_id, None)
        if not task.cancelled() and task.exception():
            LOGGER.warning("Run settlement ended (%s)", type(task.exception()).__name__)

    async def reserve(self, owner_id, run_id):
        if self._closing:
            raise RunOperationError("SERVICE_UNAVAILABLE")
        return await self._repository.reserve_execution(owner_id, run_id)

    async def execute_run(self, run_id: str, *, owner_id: str) -> RunSnapshot:
        return await self.execute_claim(await self.reserve(owner_id, run_id))

    async def execute_claim(self, claim):
        submitted = acquired = allocated = False
        try:
            while not self._closing:
                elapsed = (datetime.now(timezone.utc) - claim.created_at).total_seconds()
                remaining = self._settings.queue_timeout_seconds - elapsed
                if remaining <= 0:
                    return await self._repository.fail_run(claim, "QUEUE_TIMEOUT")
                try:
                    await asyncio.wait_for(self._slots.acquire(), timeout=min(remaining, 1))
                except asyncio.TimeoutError:
                    continue
                acquired = True
                if self._closing:
                    break
                started = await self._repository.start_run(claim)
                if started is not None:
                    if started.status != "running":
                        return started
                    allocated = True
                    break
                self._slots.release()
                acquired = False
                await asyncio.sleep(.5)
                await self._repository.recover()
            if self._closing:
                return await self._repository.fail_run(claim, "INTERRUPTED")
            self._signals[claim.run_id] = Event()
            task = asyncio.create_task(self._settle(claim))
            self._jobs[task] = claim
            task.add_done_callback(self._done)
            submitted = True
            # Timeout changes logical state only. Settlement still owns the slot.
            try:
                return await asyncio.wait_for(asyncio.shield(task), self._settings.run_timeout_seconds)
            except asyncio.TimeoutError:
                result = await self._repository.fail_run(claim, "TIMEOUT")
                self._stop(claim.run_id)
                return result
        except asyncio.CancelledError:
            await self._repository.fail_run(claim, "INTERRUPTED")
            self._stop(claim.run_id)
            raise
        finally:
            if not submitted and acquired:
                self._slots.release()
                if allocated:
                    await self._repository.release(claim)

    async def aclose(self):
        self._closing = True
        if self._jobs:
            _, pending = await asyncio.wait(tuple(self._jobs), timeout=self._settings.shutdown_grace_seconds)
            for task in pending:
                if task in self._jobs:
                    self._stop(self._jobs[task].run_id)
            await asyncio.gather(*(self._repository.fail_run(self._jobs[t], "INTERRUPTED")
                                   for t in pending if t in self._jobs), return_exceptions=True)

        self._pool.shutdown(wait=False)

    @property
    def busy(self):
        return bool(self._jobs)

    async def drain(self):
        if self._jobs:
            await asyncio.gather(*tuple(self._jobs), return_exceptions=True)
