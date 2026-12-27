"""Opt-in Supabase test with a synthetic agent and rewrite SDK response."""
import asyncio
from types import SimpleNamespace
from uuid import uuid4
import sqlalchemy as sa

from Sources.application.run_executor import RunExecutor
from Sources.application.settings import load_settings
from Sources.infrastructure.database.repository import PostgresRunRepository
from Sources.infrastructure.database.tables import users, runs, usage_records
from test.fixtures.health_service import FakeHealthService


async def main():
    settings = load_settings(env_file=".env")
    repo = PostgresRunRepository(settings)
    service = FakeHealthService()
    executor = RunExecutor(service, repo, settings)
    owner = str(uuid4())
    seen = []

    async def rewrite(payload):
        seen.append(payload)
        return SimpleNamespace(stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
            content=[SimpleNamespace(type="text", text='{"action":"rewrite","text":"Xe máy vượt đèn đỏ bị phạt bao nhiêu?"}')])

    executor._rewriter._request = rewrite
    try:
        chat = await repo.create_conversation(owner, None)
        async def ask(query):
            run = await repo.create_run(owner, chat.id, query, str(uuid4()))
            return await executor.execute_run(run.id, owner_id=owner)

        first = await ask("Còn xe máy thì sao?")
        assert first.answer_status == "clarification_required" and service.ask_calls == 0
        result = await ask("Vượt đèn đỏ")
        assert result.status == "completed" and service.ask_calls == 1
        assert "clarification" in seen[0]
        assert "resolved_query" not in result.model_dump()
        page = await repo.list_messages(owner, chat.id, 20, None)
        assert page.items[-2].content == "Vượt đèn đỏ"
        def verify(db, _):
            row = db.execute(sa.select(runs).where(runs.c.id == result.id)).one()
            assert row.resolved_query == "Xe máy vượt đèn đỏ bị phạt bao nhiêu?"
            assert row.rewrite_version == "context-v2"
            usage = db.execute(sa.select(usage_records).where(usage_records.c.run_id == row.id)).one()
            assert usage.input_tokens == 100 and usage.output_tokens == 20
        await repo._call(verify, owner)
    finally:
        await executor.aclose()
        await executor.drain()
        def cleanup(db, uid):
            ids = sa.select(runs.c.id).where(runs.c.owner_id == uid)
            db.execute(usage_records.delete().where(usage_records.c.run_id.in_(ids)))
            db.execute(users.delete().where(users.c.id == uid))
        await repo._call(cleanup, owner)
        await repo.aclose()
    print("Context, clarification, original message, audit and usage passed")


if __name__ == "__main__":
    asyncio.run(main())
