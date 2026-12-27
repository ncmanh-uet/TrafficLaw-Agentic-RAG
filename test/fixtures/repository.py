"""Offline executor/HTTP test double only."""
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import Callable
from uuid import uuid4

from Sources.application.run_models import (EventPage, RunEvent, ConversationSnapshot, ExecutionClaim, MessageSnapshot,
                          RunError, RunOperationError, RunSnapshot)
from Sources.application.schemas import AgentResult
from Sources.application.settings import Settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class _StoredRun:
    owner_id: str
    query: str
    snapshot: RunSnapshot
    claim_token: str | None = None


class FixtureRepository:
    def __init__(self, settings: Settings, *, clock: Callable[[], datetime] = utcnow):
        self._settings = settings
        self._clock = clock
        self._lock = RLock()
        self._conversations: dict[str, tuple[str, ConversationSnapshot, bool]] = {}
        self._runs: dict[str, _StoredRun] = {}
        self._messages: dict[str, MessageSnapshot] = {}
        self._keys: dict[tuple[str, str, str], str] = {}

    def _owned_run(self, owner_id: str, run_id: str) -> _StoredRun:
        record = self._runs.get(run_id)
        if record is None or record.owner_id != owner_id:
            raise RunOperationError("NOT_FOUND")
        return record

    def _terminal(self, record: _StoredRun, *, status: str, reason: str,
                  error: RunError | None = None, result: AgentResult | None = None) -> RunSnapshot:
        run = record.snapshot
        if run.status not in {"queued", "running"}:
            return run.model_copy(deep=True)
        now = self._clock()
        message = self._messages[run.assistant_message_id].model_copy(update={
            "status": status, "content": result.content if result else None,
            "answer_status": result.answer_status if result else None,
            "sources": result.sources if result else (),
        })
        self._messages[message.id] = message
        record.snapshot = run.model_copy(update={
            "latest_event_id": "4" if status == "completed" else "3",
            "status": status, "stop_reason": reason, "error": error,
            "answer_status": message.answer_status, "finished_at": now,
            "processing_time_ms": (now - run.started_at).total_seconds() * 1000 if run.started_at else None,
            "total_latency_ms": (now - run.created_at).total_seconds() * 1000,
            "result": message if status == "completed" else None,
        })
        owner, conversation, custom_title = self._conversations[run.conversation_id]
        if conversation.active_run_id == run.id:
            self._conversations[run.conversation_id] = (owner, conversation.model_copy(update={
                "active_run_id": None, "updated_at": now,
            }), custom_title)
        return record.snapshot.model_copy(deep=True)

    async def create_conversation(self, owner_id: str, title: str | None) -> ConversationSnapshot:
        with self._lock:
            now = self._clock()
            snapshot = ConversationSnapshot(id=str(uuid4()), title=title or "Cuộc trò chuyện mới",
                                            created_at=now, updated_at=now)
            self._conversations[snapshot.id] = (owner_id, snapshot, title is not None)
            return snapshot.model_copy(deep=True)

    async def create_run(self, owner_id: str, conversation_id: str, query: str, key: str) -> RunSnapshot:
        with self._lock:
            conversation_row = self._conversations.get(conversation_id)
            if conversation_row is None or conversation_row[0] != owner_id:
                raise RunOperationError("NOT_FOUND")
            scope = (owner_id, conversation_id, key)
            if scope in self._keys:
                record = self._runs[self._keys[scope]]
                if record.query != query:
                    raise RunOperationError("IDEMPOTENCY_CONFLICT")
                return record.snapshot.model_copy(deep=True)
            for record in self._runs.values():
                if record.owner_id == owner_id and record.snapshot.status in {"queued", "running"}:
                    raise RunOperationError("ACTIVE_RUN_EXISTS", {
                        "active_run_id": record.snapshot.id, "conversation_id": record.snapshot.conversation_id})
            if sum(record.snapshot.status == "queued" for record in self._runs.values()) >= self._settings.max_queued_runs:
                raise RunOperationError("QUEUE_FULL")
            owner, conversation, custom_title = self._conversations[conversation_id]
            now = self._clock()
            run_id, user_id, assistant_id = str(uuid4()), str(uuid4()), str(uuid4())
            run = RunSnapshot(id=run_id, conversation_id=conversation_id, user_message_id=user_id,
                              assistant_message_id=assistant_id, status="queued", created_at=now,
                              events_url=f"{self._settings.api_prefix}/runs/{run_id}/events",
                              latest_event_id="1", execute_url=f"{self._settings.api_prefix}/runs/{run_id}/execute")
            self._messages[user_id] = MessageSnapshot(id=user_id, conversation_id=conversation_id,
                role="user", content=query, created_at=now, status="accepted")
            self._messages[assistant_id] = MessageSnapshot(id=assistant_id, conversation_id=conversation_id,
                role="assistant", created_at=now, status="queued", run_id=run_id, in_reply_to_message_id=user_id)
            self._runs[run_id] = _StoredRun(owner_id, query, run)
            self._keys[scope] = run_id
            title = conversation.title
            if not custom_title and title == "Cuộc trò chuyện mới":
                title = " ".join(query.split())[:100]
            self._conversations[conversation_id] = (owner, conversation.model_copy(update={
                "active_run_id": run_id, "updated_at": now, "title": title,
            }), True)
            return run.model_copy(deep=True)

    async def get_run(self, owner_id: str, run_id: str) -> RunSnapshot:
        with self._lock:
            record = self._owned_run(owner_id, run_id)
            return record.snapshot.model_copy(deep=True)

    async def purge_events(self):
        pass

    async def read_events(self, owner_id, run_id, after):
        run = await self.get_run(owner_id, run_id)
        events = [RunEvent(1, "run.queued", run.created_at, {"status": "queued"})]
        if run.started_at:
            events.append(RunEvent(2, "run.started", run.started_at, {"status": "running"}))
        if run.finished_at:
            if run.result:
                events.append(RunEvent(3, "answer.final", run.finished_at,
                                       {"message": run.result.model_dump(mode="json")}))
            events.append(RunEvent(len(events)+1, "run."+run.status, run.finished_at,
                                   {"run": run.model_dump(mode="json")}))
        if after > len(events):
            raise RunOperationError("INVALID_EVENT_CURSOR")
        return EventPage(tuple(events[after:]), bool(run.finished_at))

    async def reserve_execution(self, owner_id: str, run_id: str) -> ExecutionClaim:
        with self._lock:
            record = self._owned_run(owner_id, run_id)
            if record.snapshot.status == "running" or (record.claim_token and record.snapshot.status == "queued"):
                raise RunOperationError("RUN_ALREADY_RUNNING")
            if record.snapshot.status != "queued":
                raise RunOperationError("RUN_NOT_EXECUTABLE")
            record.claim_token = str(uuid4())
            return ExecutionClaim(run_id, owner_id, record.snapshot.created_at, record.claim_token, record.query)

    def _claimed(self, claim: ExecutionClaim) -> _StoredRun:
        record = self._owned_run(claim.owner_id, claim.run_id)
        if record.claim_token != claim.token:
            raise RunOperationError("RUN_NOT_EXECUTABLE")
        return record

    async def record_resolution(self, claim, resolution):
        return self._claimed(claim).snapshot.status == "running"

    def record_progress(self, claim, code):
        pass

    async def recover(self):
        pass

    async def is_running(self, claim):
        return self._claimed(claim).snapshot.status == "running"

    async def cancel_run(self, owner_id, run_id):
        with self._lock:
            return self._terminal(self._owned_run(owner_id, run_id), status="cancelled", reason="CANCELLED")

    async def heartbeat(self, claim):
        return True

    async def release(self, claim):
        pass

    async def start_run(self, claim: ExecutionClaim) -> RunSnapshot:
        with self._lock:
            record = self._claimed(claim)
            if record.snapshot.status == "cancelled":
                return record.snapshot
            if record.snapshot.status != "queued":
                raise RunOperationError("RUN_NOT_EXECUTABLE")
            now = self._clock()
            record.snapshot = record.snapshot.model_copy(update={"status": "running", "latest_event_id": "2", "started_at": now,
                "queue_time_ms": (now - record.snapshot.created_at).total_seconds() * 1000})
            message_id = record.snapshot.assistant_message_id
            self._messages[message_id] = self._messages[message_id].model_copy(update={"status": "running"})
            return record.snapshot.model_copy(deep=True)

    async def finish_run(self, claim: ExecutionClaim, result: AgentResult) -> RunSnapshot:
        with self._lock:
            record = self._claimed(claim)
            error = RunError(**result.error.model_dump()) if result.error else None
            return self._terminal(record, status=result.status, reason=result.stop_reason,
                                  error=error, result=result if result.status == "completed" else None)

    async def fail_run(self, claim: ExecutionClaim, code: str) -> RunSnapshot:
        with self._lock:
            record = self._claimed(claim)
            return self._terminal(record, status="failed", reason=code, error=RunError(
                code=code, message="Không thể hoàn tất lượt chạy. Vui lòng thử lại."))
