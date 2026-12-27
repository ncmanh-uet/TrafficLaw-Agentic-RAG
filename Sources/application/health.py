"""Readiness probes with a bounded dedicated worker, single flight and short cache.

No model calls or application-storage fallback lives here. New dependencies
register real probes at the composition root when they are implemented.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import logging
import re
import time
from typing import Callable, Literal

LOGGER = logging.getLogger(__name__)
ReadinessStatus = Literal["ready", "degraded", "not_ready"]


@dataclass(frozen=True)
class ReadinessProbe:
    name: str
    check: Callable[[], bool]
    required: bool = True

    def __post_init__(self):
        if re.fullmatch(r"[a-z][a-z0-9_]{0,63}", self.name) is None:
            raise ValueError("Probe names must be safe fixed identifiers")


class ReadinessMonitor:
    def __init__(self, probes: tuple[ReadinessProbe, ...], *,
                 service_available: Callable[[], bool], web_configured: Callable[[], bool],
                 timeout_seconds: float = 3, cache_seconds: float = 10,
                 clock: Callable[[], float] = time.monotonic):
        if len({probe.name for probe in probes}) != len(probes):
            raise ValueError("Readiness probe names must be unique")
        self._probes = probes
        self._service_available = service_available
        self._web_configured = web_configured
        self._timeout = timeout_seconds
        self._cache_seconds = cache_seconds
        self._clock = clock
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="traffic-health")
        self._lock = asyncio.Lock()
        self._physical: Future | None = None
        self._refresh_task: asyncio.Task | None = None
        self._cached: ReadinessStatus | None = None
        self._cached_at = 0.0
        self._last_logged: tuple[str, str] | None = None
        self._started = False
        self._stopping = False

    def mark_started(self) -> None:
        self._started = True

    def mark_stopping(self) -> None:
        # Checked before cache, so a cached ready cannot mask shutdown.
        self._stopping = True

    def _available(self) -> bool:
        try:
            return self._started and not self._stopping and self._service_available() is True
        except Exception:
            LOGGER.warning("Readiness code=SERVICE_STATE_ERROR")
            return False

    def _remember(self, status: ReadinessStatus, code: str) -> ReadinessStatus:
        self._cached, self._cached_at = status, self._clock()
        if self._last_logged != (status, code):
            log = LOGGER.info if status == "ready" else LOGGER.warning
            log("Readiness status=%s code=%s", status, code)
            self._last_logged = (status, code)
        return status

    def _check_probes(self) -> tuple[bool, bool]:
        required_ok = any(probe.required for probe in self._probes)
        optional_ok = True
        for probe in self._probes:
            try:
                healthy = probe.check() is True
                if not healthy:
                    LOGGER.warning("Readiness probe=%s code=PROBE_UNHEALTHY", probe.name)
            except Exception as exc:
                # Never log str(exc): SDK errors can include URLs or credentials.
                LOGGER.warning("Readiness probe=%s code=PROBE_ERROR type=%s", probe.name, type(exc).__name__)
                healthy = False
            if probe.required:
                required_ok = required_ok and healthy
            else:
                optional_ok = optional_ok and healthy
        return required_ok, optional_ok

    async def _refresh(self) -> ReadinessStatus:
        if not self._available():
            return self._remember("not_ready", "SERVICE_UNAVAILABLE")
        if not any(probe.required for probe in self._probes):
            return self._remember("not_ready", "NO_REQUIRED_PROBES")
        self._physical = self._pool.submit(self._check_probes)
        future = asyncio.wrap_future(self._physical)
        # A timed-out await must not cancel the physical call or permit another
        # one to queue behind it. Retrieve any late exception without logging it.
        future.add_done_callback(lambda item: item.exception() if not item.cancelled() else None)
        try:
            required_ok, optional_ok = await asyncio.wait_for(asyncio.shield(future), timeout=self._timeout)
        except asyncio.TimeoutError:
            return self._remember("not_ready", "PROBE_TIMEOUT")
        except Exception:
            return self._remember("not_ready", "PROBE_BATCH_ERROR")
        if not self._available():
            return self._remember("not_ready", "SERVICE_UNAVAILABLE")
        if not required_ok:
            return self._remember("not_ready", "REQUIRED_DEPENDENCY_UNAVAILABLE")
        try:
            web_configured = self._web_configured() is True
        except Exception:
            web_configured = False
        if not optional_ok or not web_configured:
            return self._remember("degraded", "OPTIONAL_CAPABILITY_UNAVAILABLE")
        return self._remember("ready", "REQUIRED_DEPENDENCIES_AVAILABLE")

    async def status(self) -> ReadinessStatus:
        if not self._available():
            return "not_ready"
        async with self._lock:
            if not self._available():
                return "not_ready"
            if self._cached is not None and self._clock() - self._cached_at < self._cache_seconds:
                return self._cached
            if self._refresh_task is None or self._refresh_task.done():
                if self._physical is not None and not self._physical.done():
                    return self._remember("not_ready", "PROBE_STILL_RUNNING")
                self._refresh_task = asyncio.create_task(self._refresh())
            refresh = self._refresh_task
        status = await asyncio.shield(refresh)
        return status if self._available() else "not_ready"

    async def aclose(self) -> None:
        self.mark_stopping()
        if self._refresh_task is not None:
            await asyncio.shield(self._refresh_task)
        # Drain the actual SDK call before the owning service closes Qdrant.
        # Python cannot safely kill a thread whose network call ignored timeout.
        await asyncio.to_thread(self._pool.shutdown, wait=True, cancel_futures=False)
