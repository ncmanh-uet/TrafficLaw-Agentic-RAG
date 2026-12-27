"""Owner-scoped keyset pagination and conversion to public snapshots."""
from collections import defaultdict
from uuid import UUID, uuid4
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert

from Sources.application.run_models import (
    ConversationPage, ConversationSnapshot, MessagePage, MessageSnapshot,
    RunError, RunOperationError, RunSnapshot,
)
from Sources.application.schemas import Citation
from .tables import conversations as chats, messages, runs, message_sources as sources, users, run_events

ACTIVE = ("queued", "running")


def uid(value):
    try:
        return UUID(str(value))
    except ValueError:
        raise RunOperationError("NOT_FOUND") from None


def required(row):
    if row is None:
        raise RunOperationError("NOT_FOUND")
    return row


def snapshot(model, row, **extra):
    fields = {k: str(v) if isinstance(v, UUID) else v for k, v in row.items()
              if k in model.model_fields}
    return model(**(fields | extra))


def conversation_query(owner):
    active = sa.select(runs.c.id).where(
        runs.c.conversation_id == chats.c.id, runs.c.status.in_(ACTIVE)).scalar_subquery()
    return sa.select(chats, active.label("active_run_id")).where(chats.c.owner_id == owner)


def read_messages(db, rows):
    grouped = defaultdict(list)
    ids = [r.id for r in rows if r.role == "assistant" and r.status == "completed"]
    if ids:
        query = sa.select(sources).where(sources.c.message_id.in_(ids)).order_by(
            sa.func.length(sources.c.source_id), sources.c.source_id)
        for source in db.execute(query).mappings():
            grouped[source.message_id].append(snapshot(Citation, source))
    return [snapshot(MessageSnapshot, r, sources=tuple(grouped[r.id])) for r in rows]


def latest_id(db, run_id):
    return db.scalar(sa.select(sa.func.max(run_events.c.event_id)).where(run_events.c.run_id == run_id))


def run_snapshot(db, row):
    result = error = None
    if row.status == "completed":
        msg = db.execute(sa.select(messages).where(messages.c.id == row.assistant_message_id)).mappings().one()
        result = read_messages(db, [msg])[0]
    if row.error_code:
        error = RunError(code=row.error_code, retryable=row.error_retryable,
                         message=("Không thể xác định ngữ cảnh. Vui lòng thử lại." if row.error_code == "REWRITE_FAILED"
                                  else "Không thể hoàn tất lượt chạy. Vui lòng thử lại."))
    number = row.purged_event_id or latest_id(db, row.id)
    return snapshot(RunSnapshot, row, result=result, error=error,
                    latest_event_id=str(number) if number is not None else None,
                    events_url=f"/api/v1/runs/{row.id}/events",
                    execute_url=f"/api/v1/runs/{row.id}/execute" if row.execution_mode == "direct" else None)


def page(db, query, table, stamp, limit, cursor):
    # A random row UUID is the opaque anchor. Resolve it only in this scope.
    if cursor is not None:
        try:
            anchor = UUID(cursor)
        except ValueError:
            raise RunOperationError("INVALID_CURSOR") from None
        point = db.scalar(query.with_only_columns(stamp).where(table.c.id == anchor))
        if point is None:
            raise RunOperationError("INVALID_CURSOR")
        query = query.where(sa.tuple_(stamp, table.c.id) < (point, anchor))
    rows = db.execute(query.order_by(stamp.desc(), table.c.id.desc()).limit(limit + 1)).mappings().all()
    return rows[:limit], str(rows[limit - 1].id) if len(rows) > limit else None


class History:
    def _create_conversation(self, db, owner, title):
        db.execute(insert(users).values(id=owner).on_conflict_do_nothing())
        row = db.execute(chats.insert().values(id=uuid4(), owner_id=owner,
            title=title or "Cuộc trò chuyện mới", auto_title=title is None).returning(chats)).mappings().one()
        return snapshot(ConversationSnapshot, row)

    def _get_conversation(self, db, owner, chat):
        row = db.execute(conversation_query(owner).where(chats.c.id == uid(chat))).mappings().first()
        return snapshot(ConversationSnapshot, required(row))

    def _list_conversations(self, db, owner, limit, cursor):
        rows, key = page(db, conversation_query(owner), chats, chats.c.updated_at, limit, cursor)
        return ConversationPage(items=[snapshot(ConversationSnapshot, r) for r in rows],
                                next_cursor=key, has_more=key is not None)

    def _rename_conversation(self, db, owner, chat, title):
        required(db.scalar(chats.update().where(chats.c.id == uid(chat), chats.c.owner_id == owner)
                           .values(title=title, auto_title=False, updated_at=sa.func.clock_timestamp())
                           .returning(chats.c.id)))
        return self._get_conversation(db, owner, chat)

    def _delete_conversation(self, db, owner, chat):
        # Cascading deletion removes the execution claim in the same commit.
        required(db.scalar(chats.delete().where(chats.c.id == uid(chat), chats.c.owner_id == owner)
                           .returning(chats.c.id)))

    def _list_messages(self, db, owner, chat, limit, cursor):
        self._get_conversation(db, owner, chat)
        query = sa.select(messages).where(messages.c.conversation_id == uid(chat))
        rows, key = page(db, query, messages, messages.c.created_at, limit, cursor)
        return MessagePage(items=read_messages(db, rows[::-1]), next_cursor=key, has_more=key is not None)
