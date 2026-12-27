"""Opt-in remote constraint checks. All synthetic data rolls back, even on failure.

Run: python -m test.integration.check_database_schema --env-file .env
Never downgrades, truncates, or deletes existing application records.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

from Sources.application.settings import load_settings
from Sources.infrastructure.database.connection import build_database_engine
from Sources.infrastructure.database.tables import (
    metadata, users, conversations, messages, runs, message_sources,
    run_events, feedback, usage_records, idempotency_keys,
)


def verify(connection):
    passed = []

    def rejects(name, operation):
        savepoint = connection.begin_nested()
        try:
            operation()
            connection.execute(sa.text("SET CONSTRAINTS ALL IMMEDIATE"))
        except IntegrityError:
            savepoint.rollback()
            passed.append(name)
        else:
            savepoint.rollback()
            raise AssertionError(name)
        connection.execute(sa.text("SET CONSTRAINTS ALL DEFERRED"))

    owner, other = uuid4(), uuid4()
    chat, sibling, foreign = uuid4(), uuid4(), uuid4()
    user_message, assistant, run = uuid4(), uuid4(), uuid4()
    connection.execute(users.insert(), [{"id": owner}, {"id": other}])
    connection.execute(conversations.insert(), [
        {"id": chat, "owner_id": owner, "title": "Synthetic P2-01"},
        {"id": sibling, "owner_id": owner, "title": "Synthetic sibling"},
        {"id": foreign, "owner_id": other, "title": "Synthetic foreign"},
    ])
    connection.execute(messages.insert(), [
        {"id": user_message, "conversation_id": chat, "role": "user", "content": "Synthetic question", "status": "accepted"},
        {"id": assistant, "conversation_id": chat, "role": "assistant", "content": None, "status": "queued"},
    ])
    row = {"id": run, "conversation_id": chat, "owner_id": owner,
           "user_message_id": user_message, "assistant_message_id": assistant, "status": "queued"}
    connection.execute(runs.insert().values(**row))
    connection.execute(messages.update().where(messages.c.id == assistant).values(run_id=run, in_reply_to_message_id=user_message))
    connection.execute(sa.text("SET CONSTRAINTS ALL IMMEDIATE"))
    connection.execute(sa.text("SET CONSTRAINTS ALL DEFERRED"))
    passed.append("valid_circular_message_run_transaction")

    def extra_run(conversation_id, owner_id):
        q, a, r = uuid4(), uuid4(), uuid4()
        connection.execute(messages.insert(), [
            {"id": q, "conversation_id": conversation_id, "role": "user", "content": "Synthetic extra", "status": "accepted"},
            {"id": a, "conversation_id": conversation_id, "role": "assistant", "content": None, "status": "queued"},
        ])
        connection.execute(runs.insert().values(id=r, conversation_id=conversation_id, owner_id=owner_id,
                                                user_message_id=q, assistant_message_id=a, status="queued"))

    rejects("one_active_run_per_conversation", lambda: extra_run(chat, owner))
    rejects("one_active_run_per_owner_across_chats", lambda: extra_run(sibling, owner))
    rejects("run_owner_matches_conversation", lambda: extra_run(foreign, uuid4()))
    rejects("message_reply_same_conversation", lambda: connection.execute(messages.insert().values(
        id=uuid4(), conversation_id=foreign, role="assistant", status="queued", in_reply_to_message_id=user_message)))
    rejects("invalid_run_state", lambda: connection.execute(runs.update().where(runs.c.id == run).values(status="invalid")))
    rejects("terminal_requires_finished_at", lambda: connection.execute(runs.update().where(runs.c.id == run).values(status="cancelled")))
    rejects("user_question_length", lambda: connection.execute(messages.insert().values(
        id=uuid4(), conversation_id=chat, role="user", status="accepted", content="x" * 4001)))
    rejects("completed_answer_requires_content", lambda: connection.execute(messages.update().where(
        messages.c.id == assistant).values(status="completed", answer_status="answered")))
    rejects("nonnegative_usage", lambda: connection.execute(usage_records.insert().values(
        id=uuid4(), run_id=run, operation="generation", provider="fixture", measurement="estimated", input_tokens=-1)))
    key = uuid4()
    key_row = {"owner_id": owner, "conversation_id": chat, "operation": "create_run", "key": key,
               "request_hash": "a" * 64, "run_id": run}
    connection.execute(idempotency_keys.insert().values(**key_row))
    rejects("unique_scoped_idempotency", lambda: connection.execute(idempotency_keys.insert().values(**key_row)))

    connection.execute(runs.update().where(runs.c.id == run).values(
        status="completed", answer_status="answered", finished_at=sa.func.now()))
    connection.execute(messages.update().where(messages.c.id == assistant).values(
        status="completed", answer_status="answered", content="Synthetic answer [S1]"))
    source = {"id": uuid4(), "conversation_id": chat, "message_id": assistant,
              "source_id": "S1", "source_type": "internal", "snapshot": {"document_id": "fixture-v1"}}
    connection.execute(message_sources.insert().values(**source))
    rejects("unique_message_citation", lambda: connection.execute(message_sources.insert().values(**{**source, "id": uuid4()})))
    connection.execute(run_events.insert().values(run_id=run, event_id=1, event_type="run.completed", data={}))
    rejects("unique_run_event_sequence", lambda: connection.execute(run_events.insert().values(
        run_id=run, event_id=1, event_type="run.completed", data={})))
    connection.execute(feedback.insert().values(id=uuid4(), owner_id=owner, conversation_id=chat,
                                               message_id=assistant, rating="helpful"))
    usage_id = uuid4()
    connection.execute(usage_records.insert().values(id=usage_id, run_id=run, operation="generation",
                                                   provider="fixture", measurement="unknown"))
    # Another user can run concurrently; same owner can run after the old run terminates.
    extra_run(foreign, other)
    extra_run(sibling, owner)
    passed.append("different_users_concurrent_and_owner_after_terminal")
    connection.execute(sa.text("SET CONSTRAINTS ALL IMMEDIATE"))
    connection.execute(sa.text("SET CONSTRAINTS ALL DEFERRED"))
    connection.execute(conversations.delete().where(conversations.c.id == chat))
    connection.execute(sa.text("SET CONSTRAINTS ALL IMMEDIATE"))
    for table in (messages, runs, message_sources, feedback, idempotency_keys):
        assert connection.scalar(sa.select(sa.func.count()).select_from(table).where(table.c.conversation_id == chat)) == 0
    assert connection.scalar(sa.select(sa.func.count()).select_from(run_events).where(run_events.c.run_id == run)) == 0
    assert connection.scalar(sa.select(usage_records.c.run_id).where(usage_records.c.id == usage_id)) is None
    assert connection.scalar(sa.select(sa.func.count()).select_from(usage_records).where(usage_records.c.id == usage_id)) == 1
    passed.extend(["conversation_children_cascade", "usage_survives_without_run_link"])
    return passed, (owner, other)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", required=True)
    parser.add_argument("--output", default="reports/database/P2-01-schema-check.json")
    args = parser.parse_args()
    engine = None
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "status": "failed"}
    try:
        engine = build_database_engine(load_settings(env_file=args.env_file), migration=True)
        with engine.connect() as connection:
            transaction = connection.begin()
            try:
                inspector = sa.inspect(connection)
                expected = {t.name for t in metadata.tables.values()}
                assert expected <= set(inspector.get_table_names(schema="trafficrag"))
                revision = connection.scalar(sa.text("SELECT version_num FROM trafficrag.alembic_version"))
                assert revision == "20261115_0005"
                tls = bool(connection.connection.driver_connection.pgconn.ssl_in_use)
                assert tls
                rls_count = connection.scalar(sa.text("SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname='trafficrag' AND c.relname <> 'alembic_version' AND c.relkind='r' AND c.relrowsecurity"))
                assert rls_count == 10
                passed, fixture_owners = verify(connection)
            finally:
                transaction.rollback()
            leftovers = connection.scalar(sa.select(sa.func.count()).select_from(users).where(users.c.id.in_(fixture_owners)))
            assert leftovers == 0
            report.update(status="passed", revision=revision, client_tls=tls, application_tables=10,
                          rls_tables=rls_count, checks=passed, fixture_users_remaining=leftovers,
                          cleanup="outer transaction rollback; existing records untouched",
                          destructive_downgrade_run=False)
    except Exception as exc:
        report.update(error_type=type(exc).__name__, message="Check failed; raw database errors suppressed")
    finally:
        if engine is not None:
            engine.dispose()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
