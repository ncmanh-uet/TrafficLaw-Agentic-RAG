"""Direct execution and read-only replay over the same persisted event stream."""
import asyncio
from collections import Counter
import json
import logging
import re
from time import monotonic

import anyio
from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import StreamingResponse
from starlette.exceptions import HTTPException

from Sources.application.run_models import Identity, RunOperationError
from .dependencies import get_current_identity, get_dispatcher, get_repository
from .schemas import ERROR_RESPONSES, ExecuteBody

LOGGER = logging.getLogger(__name__)
POLL_SECONDS = 1
HEARTBEAT_SECONDS = 15
SESSION_SECONDS = 300
router = APIRouter(responses=ERROR_RESPONSES)
SSE_RESPONSE = {200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}}


class StreamLimits:
    def __init__(self):
        self.active = Counter()
        self.next_cleanup = monotonic() + 86400

    def acquire(self, owner):
        if sum(self.active.values()) >= 10 or self.active[owner] >= 2:
            raise RunOperationError("STREAM_LIMIT")
        self.active[owner] += 1

    def release(self, owner):
        self.active[owner] -= 1
        if not self.active[owner]:
            del self.active[owner]

    async def cleanup_due(self, repository):
        if monotonic() >= self.next_cleanup:
            self.next_cleanup = monotonic() + 86400
            await repository.purge_events()


def cursor(header, query):
    values = [v for v in (header, query) if v is not None]
    if any(not re.fullmatch(r"[0-9]{1,19}", v) for v in values) or len(set(values)) > 1:
        raise RunOperationError("INVALID_EVENT_CURSOR")
    return int(values[0]) if values else 0


def frame(run_id, event):
    data = dict(schema_version=event.schema_version, run_id=run_id, event_id=str(event.event_id),
                occurred_at=event.occurred_at.isoformat(), data=event.data)
    return f"id: {event.event_id}\nevent: {event.kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class EventStream(StreamingResponse):
    media_type = "text/event-stream"

    def __init__(self, repository, limits, owner, run, page, after, dispatcher=None, claim=None):
        self.repository = repository
        self.limits = limits
        self.owner = owner
        self.run = run
        self.page = page
        self.after = after
        self.dispatcher = dispatcher
        self.claim = claim
        self.execution = None
        super().__init__(self.frames(), headers={"Cache-Control": "no-store, no-transform",
                                                "X-Accel-Buffering": "no"})

    async def __call__(self, scope, receive, send):
        try:
            if self.claim is not None:
                self.execution = asyncio.create_task(self.dispatcher.execute_claim(self.claim))
            await super().__call__(scope, receive, send)
        finally:
            self.limits.release(self.owner)
            if self.execution is not None:
                with anyio.CancelScope(shield=True):
                    if not self.execution.done():
                        self.execution.cancel()
                    await asyncio.gather(self.execution, return_exceptions=True)

    async def frames(self):
        deadline = monotonic() + SESSION_SECONDS
        last_sent = monotonic()
        page = self.page
        try:
            while monotonic() < deadline:
                for event in page.events:
                    self.after = event.event_id
                    yield frame(self.run, event)
                    last_sent = monotonic()
                if page.terminal:
                    return
                if self.execution is not None and self.execution.done():
                    self.execution.result()
                if not page.events:
                    if monotonic() - last_sent >= HEARTBEAT_SECONDS:
                        yield ": heartbeat\n\n"
                        last_sent = monotonic()
                    await asyncio.sleep(min(POLL_SECONDS, max(0, deadline-monotonic())))
                page = await self.repository.read_events(self.owner, self.run, self.after)
        except Exception as exc:
            LOGGER.warning("Stream read failed (%s)", type(exc).__name__)
            yield 'event: stream.error\ndata: {"code":"STREAM_UNAVAILABLE"}\n\n'


async def open_stream(request, repository, owner, run, after, dispatcher=None):
    accept = request.headers.get("accept", "*/*")
    if "text/event-stream" not in accept and "*/*" not in accept:
        raise HTTPException(406)
    limits = request.app.state.streams
    limits.acquire(owner)
    try:
        await limits.cleanup_due(repository)
        page = await repository.read_events(owner, run, after)
        claim = await dispatcher.reserve(owner, run) if dispatcher else None
        return EventStream(repository, limits, owner, run, page, after, dispatcher, claim)
    except BaseException:
        limits.release(owner)
        raise


@router.get("/runs/{run_id}/events", response_class=StreamingResponse, responses=SSE_RESPONSE)
async def events(run_id: str, request: Request, after_event_id: str | None = None,
                 last_event_id: str | None = Header(default=None),
                 identity: Identity = Depends(get_current_identity), repository=Depends(get_repository)):
    return await open_stream(request, repository, identity.user_id, run_id,
                             cursor(last_event_id, after_event_id))


@router.post("/runs/{run_id}/execute", response_class=StreamingResponse, responses=SSE_RESPONSE)
async def execute_run(run_id: str, body: ExecuteBody, request: Request,
                      identity: Identity = Depends(get_current_identity),
                      repository=Depends(get_repository), dispatcher=Depends(get_dispatcher)):
    return await open_stream(request, repository, identity.user_id, run_id, 0, dispatcher)
