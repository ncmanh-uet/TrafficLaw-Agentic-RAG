"""One short transaction per operation. Agent execution never owns a DB connection."""
import asyncio
from datetime import timedelta
from hashlib import sha256
from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from Sources.application.health import ReadinessProbe
from Sources.application.run_models import ExecutionClaim, RunOperationError
from .connection import build_database_engine
from .history import ACTIVE, History, required, run_snapshot, uid
from .tables import conversations as chats, idempotency_keys as keys, messages, message_sources, runs


from .events import EventReader, progress, transition
from .leases import Leases
from .tables import execution_slots as slots, usage_records, run_events


class PostgresRunRepository(History, Leases, EventReader):
    def __init__(self, settings):
        self.worker_id = uuid4()
        self.settings = settings
        self.engine = build_database_engine(settings)

    def readiness_probes(self):
        return (ReadinessProbe("database", self._probe),)

    def _probe(self):
        with self.engine.connect() as db:
            db.execute(sa.select(runs.c.claim_token, chats.c.auto_title, runs.c.resolved_query, runs.c.rewrite_version, runs.c.purged_event_id).select_from(
                runs.join(chats, runs.c.conversation_id == chats.c.id)).limit(0))
            db.execute(sa.select(run_events.c.event_id).limit(0))
            return db.scalar(sa.select(sa.func.count()).select_from(slots)) == 5

    async def aclose(self):
        await asyncio.to_thread(self.engine.dispose)

    def _transaction(self, operation, owner, *args):
        try:
            with self.engine.begin() as db:
                return operation(db, uid(owner), *args)
        except SQLAlchemyError:
            raise RunOperationError("SERVICE_UNAVAILABLE") from None

    async def _call(self, operation, owner, *args):
        return await run_in_threadpool(self._transaction, operation, owner, *args)

    async def create_conversation(self, owner_id, title):
        return await self._call(self._create_conversation, owner_id, title)

    async def get_conversation(self, owner_id, conversation_id):
        return await self._call(self._get_conversation, owner_id, conversation_id)

    async def list_conversations(self, owner_id, limit, cursor):
        return await self._call(self._list_conversations, owner_id, limit, cursor)

    async def rename_conversation(self, owner_id, conversation_id, title):
        return await self._call(self._rename_conversation, owner_id, conversation_id, title)

    async def delete_conversation(self, owner_id, conversation_id):
        return await self._call(self._delete_conversation, owner_id, conversation_id)

    async def list_messages(self, owner_id, conversation_id, limit, cursor):
        return await self._call(self._list_messages, owner_id, conversation_id, limit, cursor)

    async def create_run(self, owner_id, conversation_id, query, key):
        await self.recover()
        return await self._call(self._create_run, owner_id, uid(conversation_id), query, uid(key))

    async def retry_run(self, owner_id, run_id, key):
        await self.recover()
        return await self._call(self._retry, owner_id, uid(run_id), uid(key))

    def _retry(self, db, owner, target, key):
        db.execute(sa.text("SELECT pg_advisory_xact_lock(84201502)"))
        old = self._locked_run(db, owner, target)
        return self._create_run(db, owner, old.conversation_id, None, key, old)

    def _create_run(self, db, owner, chat, query, key, old=None):
        # Serialize queue admission across users, never across agent calls.
        db.execute(sa.text("SELECT pg_advisory_xact_lock(84201502)"))
        conversation = required(db.execute(sa.select(chats).where(
            chats.c.owner_id == owner, chats.c.id == chat).with_for_update()).mappings().first())
        operation = "retry" if old is not None else "create_run"
        digest = sha256((str(old.id) if old is not None else query).encode()).hexdigest()
        previous = db.execute(sa.select(keys).filter_by(owner_id=owner, conversation_id=chat,
                              operation=operation, key=key)).mappings().first()
        if previous:
            if previous.request_hash != digest:
                raise RunOperationError("IDEMPOTENCY_CONFLICT")
            return run_snapshot(db, self._locked_run(db, owner, previous.run_id))
        if old is not None:
            latest = db.scalar(sa.select(runs.c.id).where(runs.c.conversation_id == chat)
                               .order_by(runs.c.created_at.desc(), runs.c.id.desc()).limit(1))
            if old.status not in ("failed", "cancelled") or latest != old.id:
                raise RunOperationError("RETRY_NOT_ALLOWED")
        busy = db.execute(sa.select(runs.c.id, runs.c.conversation_id).where(
            runs.c.owner_id == owner, runs.c.status.in_(ACTIVE))).first()
        if busy:
            raise RunOperationError("ACTIVE_RUN_EXISTS", {"active_run_id": str(busy.id),
                                    "conversation_id": str(busy.conversation_id)})
        count = db.scalar(sa.select(sa.func.count()).select_from(runs).where(
            runs.c.status == "queued", runs.c.created_at >
            sa.func.clock_timestamp() - timedelta(seconds=self.settings.queue_timeout_seconds)))
        if count >= self.settings.max_queued_runs:
            raise RunOperationError("QUEUE_FULL")
        question, answer, run = uuid4(), uuid4(), uuid4()
        now = db.scalar(sa.select(sa.func.clock_timestamp()))
        if old is None:
            db.execute(messages.insert().values(id=question, conversation_id=chat, role="user",
                       content=query, status="accepted", created_at=now))
        else:
            question = old.user_message_id
        db.execute(messages.insert().values(id=answer, conversation_id=chat, role="assistant",
                   status="queued", run_id=run, in_reply_to_message_id=question,
                   supersedes_message_id=old.assistant_message_id if old is not None else None,
                   created_at=now + timedelta(microseconds=1)))
        row = db.execute(runs.insert().values(id=run, conversation_id=chat, owner_id=owner,
            user_message_id=question, assistant_message_id=answer, status="queued", created_at=now,
            retry_of_run_id=old.id if old is not None else None,
            provider=self.settings.generator_provider, model=self.settings.generator_model,
            execution_mode=self.settings.execution_mode).returning(runs)).mappings().one()
        db.execute(keys.insert().values(owner_id=owner, conversation_id=chat, key=key,
                   operation=operation, request_hash=digest, run_id=run))
        title = " ".join(query.split())[:100] if old is None and conversation.auto_title else conversation.title
        db.execute(chats.update().where(chats.c.id == chat).values(title=title, auto_title=False, updated_at=now))
        return transition(db, row)

    def record_progress(self, claim, code):
        self._transaction(self._progress, claim.owner_id, claim, code)

    def _progress(self, db, owner, claim, code):
        row = self._locked_run(db, owner, uid(claim.run_id))
        if row.status == "running" and row.claim_token == uid(claim.token) and db.scalar(
                sa.select(slots.c.slot_id).where(self._owned_slot(claim),
                slots.c.lease_until > sa.func.clock_timestamp()).with_for_update()):
            progress(db, row, code)

    @staticmethod
    def _locked_run(db, owner, run):
        # Lock parent first, matching delete and admission lock order.
        required(db.scalar(sa.select(chats.c.id).where(chats.c.owner_id == owner,
            chats.c.id == sa.select(runs.c.conversation_id).where(runs.c.id == run,
            runs.c.owner_id == owner).scalar_subquery()).with_for_update()))
        return required(db.execute(sa.select(runs).where(runs.c.id == run,
            runs.c.owner_id == owner).with_for_update()).mappings().first())

    async def get_run(self, owner_id, run_id):
        await self.recover()
        return await self._call(self._get_run, owner_id, uid(run_id))

    def _get_run(self, db, owner, run):
        row = required(db.execute(sa.select(runs).where(runs.c.id == run,
            runs.c.owner_id == owner).with_for_update(read=True)).mappings().first())
        return run_snapshot(db, row)

    async def reserve_execution(self, owner_id, run_id):
        await self.recover()
        claim = await self._call(self._reserve, owner_id, uid(run_id))
        if claim is None:
            raise RunOperationError("RUN_NOT_EXECUTABLE")
        return claim

    def _reserve(self, db, owner, run):
        row = self._locked_run(db, owner, run)
        if row.status == "queued" and db.scalar(sa.select(sa.func.clock_timestamp())) >= (
                row.created_at + timedelta(seconds=self.settings.queue_timeout_seconds)):
            self._expire(db, owner)
            return None
        if row.status == "running" or (row.status == "queued" and row.claim_token):
            raise RunOperationError("RUN_ALREADY_RUNNING")
        if row.status != "queued":
            raise RunOperationError("RUN_NOT_EXECUTABLE")
        token = uuid4()
        db.execute(runs.update().where(runs.c.id == run).values(claim_token=token))
        question = messages.alias("question")
        answer = messages.alias("answer")
        previous = runs.alias("previous")
        current = db.execute(sa.select(messages.c.content, messages.c.created_at).where(
            messages.c.id == row.user_message_id)).one()
        history = db.execute(sa.select(question.c.content, answer.c.content, answer.c.answer_status)
            .select_from(previous.join(question, question.c.id == previous.c.user_message_id)
                         .join(answer, answer.c.id == previous.c.assistant_message_id))
            .where(previous.c.owner_id == owner, previous.c.conversation_id == row.conversation_id,
                   previous.c.status == "completed", answer.c.status == "completed",
                   question.c.role == "user", answer.c.role == "assistant",
                   sa.tuple_(question.c.created_at, question.c.id) < (current.created_at, row.user_message_id))
            .order_by(question.c.created_at.desc(), question.c.id.desc(), previous.c.id.desc())
            .limit(6)).all()
        return ExecutionClaim(str(run), str(owner), row.created_at, str(token), current.content,
                              tuple(tuple(turn) for turn in reversed(history)))

    async def record_resolution(self, claim, resolution):
        return await self._call(self._record_resolution, claim.owner_id, claim, resolution)

    def _record_resolution(self, db, owner, claim, resolution):
        row = self._locked_run(db, owner, uid(claim.run_id))
        if row.status != "running" or row.claim_token != uid(claim.token) or row.rewrite_version is not None:
            return False
        if resolution.usage is not None:
            db.execute(usage_records.insert().values(id=uuid4(), run_id=row.id,
                provider="anthropic", operation="rewrite", **resolution.usage))
        db.execute(runs.update().where(runs.c.id == row.id).values(
            resolved_query=resolution.query, rewrite_version=resolution.version))
        return row.status == "running" and bool(db.scalar(sa.select(slots.c.slot_id).where(
            self._owned_slot(claim), slots.c.lease_until > sa.func.clock_timestamp()).with_for_update()))

    async def cancel_run(self, owner_id, run_id):
        await self.recover()
        return await self._call(self._cancel, owner_id, uid(run_id))

    def _cancel(self, db, owner, run):
        row = self._locked_run(db, owner, run)
        if row.status not in ACTIVE:
            return run_snapshot(db, row)
        return self._transition(db, owner, None, "cancelled", None, None, locked=row)

    async def finish_run(self, claim, result):
        return await self._call(self._transition, claim.owner_id, claim, result.status,
                                result.error.code if result.error else None, result)

    async def fail_run(self, claim, code):
        return await self._call(self._transition, claim.owner_id, claim, "failed", code, None)

    def _transition(self, db, owner, claim, status, code, result, locked=None):
        row = locked if locked is not None else self._locked_run(db, owner, uid(claim.run_id))
        if claim is not None and row.claim_token != uid(claim.token):
            raise RunOperationError("RUN_NOT_EXECUTABLE")
        if row.status not in ACTIVE:
            return run_snapshot(db, row)
        if claim is not None and row.status == "running" and not db.scalar(sa.select(slots.c.slot_id).where(
                self._owned_slot(claim), slots.c.lease_until > sa.func.clock_timestamp()).with_for_update()):
            raise RunOperationError("RUN_NOT_EXECUTABLE")
        now = db.scalar(sa.select(sa.func.clock_timestamp()))
        elapsed = (now - row.created_at).total_seconds() * 1000
        if status == "running" and elapsed >= self.settings.queue_timeout_seconds * 1000:
            status, code = "failed", "QUEUE_TIMEOUT"
        if status == "running":
            if row.status != "queued":
                raise RunOperationError("RUN_ALREADY_RUNNING")
            values = dict(started_at=now, queue_time_ms=elapsed)
        else:
            values = dict(progress=None, finished_at=now, total_latency_ms=elapsed, error_code=code,
                          error_retryable=code in ("INTERRUPTED", "REWRITE_FAILED") or bool(result and result.error and result.error.retryable),
                          stop_reason=result.stop_reason if result else code,
                          answer_status=result.answer_status if result else None,
                          processing_time_ms=(now-row.started_at).total_seconds()*1000 if row.started_at else None)
            if status == "cancelled":
                values.update(cancel_requested_at=now, stop_reason="CANCELLED")
            db.execute(chats.update().where(chats.c.id == row.conversation_id).values(updated_at=now))
        db.execute(messages.update().where(messages.c.id == row.assistant_message_id).values(
            status=status, content=result.content if result else None,
            answer_status=result.answer_status if result else None))
        if result and result.sources:
            db.execute(message_sources.insert(), [
                dict(id=uuid4(), conversation_id=row.conversation_id, message_id=row.assistant_message_id,
                     snapshot=s.model_dump(mode="json"), **s.model_dump()) for s in result.sources])
        updated = db.execute(runs.update().where(runs.c.id == row.id).values(
            status=status, **values).returning(runs)).mappings().one()
        return transition(db, updated)
