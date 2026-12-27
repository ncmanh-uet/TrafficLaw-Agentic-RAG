"""Uvicorn, Supabase and synthetic agents. Each invocation owns its test users."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4, UUID
import json
import time

import sqlalchemy as sa

from Sources.application.settings import load_settings
from Sources.infrastructure.database.connection import build_database_engine
from Sources.infrastructure.database.tables import users, execution_slots
from test.integration.check_history import server
from test.unit.test_api import terminal


def check():
    cfg = load_settings(env_file=".env").model_copy(update={
        "app_env": "test", "lease_heartbeat_seconds": 2, "run_timeout_seconds": 70})
    owners = [uuid4(), uuid4()]
    engine = build_database_engine(cfg, migration=True)
    checks = []
    try:
        with server(cfg, owners) as (client, agent, app), server(cfg, owners) as (other, _, second):
            chat = client.post("conversations", json={}).json()["id"]
            path = f"conversations/{chat}/runs"

            def create(query):
                return client.post(path, json={"content":query},
                                   headers={"Idempotency-Key":str(uuid4())}).json()

            def retry(run, key):
                return client.post(f"runs/{run['id']}/retry", json={}, headers={"Idempotency-Key":key})

            def cancel(run, via=client):
                return via.post(f"runs/{run['id']}/cancel", json={})

            def events(run):
                return client.get("runs/"+run["id"]+"/events").text

            first = create("slow")
            assert client.post(f"runs/{first['id']}/cancel", json={}, headers={"x-test-user":"1"}).status_code == 404
            assert client.post(f"runs/{first['id']}/retry", json={}).status_code == 400
            assert retry(first, str(uuid4())).status_code == 409
            cancelled = cancel(first).json()
            assert cancelled["status"] == "cancelled" and cancelled["stop_reason"] == "CANCELLED"
            assert cancel(first).json() == cancelled
            assert events(first).count("event: run.cancelled") == 1
            assert agent.calls == 0
            checks.extend(["ownership", "queued cancel", "repeat cancel"])
            key = str(uuid4())
            with ThreadPoolExecutor(2) as pool:
                responses = list(pool.map(lambda _: retry(first,key), range(2)))
                assert all(r.status_code == 202 for r in responses)
                run = responses[0].json()
                assert responses[1].json()["id"] == run["id"]
                assert run["retry_of_run_id"] == first["id"]
                assert run["user_message_id"] == first["user_message_id"]
                assert run["assistant_message_id"] != first["assistant_message_id"]
                assert retry(first, str(uuid4())).status_code == 409
                job = pool.submit(client.post, "runs/"+run["id"]+"/execute", json={})
                assert agent.started.wait(25)
                stopped = cancel(run, other).json()
                assert stopped["status"] == "cancelled"
                assert terminal(job.result(timeout=30)) == stopped
                deadline = time.monotonic()+15
                while time.monotonic() < deadline:
                    signal = app.state.dispatcher.executor._signals.get(run["id"])
                    if signal and signal.is_set():
                        break
                    time.sleep(.1)
                else:
                    raise AssertionError("worker did not observe cancellation")
                with engine.connect() as db:
                    assert db.scalar(sa.select(execution_slots.c.slot_id).where(
                        execution_slots.c.run_id == UUID(run["id"])))
                agent.release.set()
            assert events(run).count("event: run.cancelled") == 1
            assert "answer.final" not in events(run)
            assert retry(first,key).json()["id"] == run["id"]
            assert retry(run,key).status_code == 409
            checks.extend(["concurrent retry", "cross-worker cancel", "physical slot", "late result"])
            last = retry(run, str(uuid4())).json()
            result = terminal(client.post("runs/"+last["id"]+"/execute",json={}))
            assert result["status"] == "completed"
            assert cancel(last).json() == result
            assert retry(last,str(uuid4())).status_code == 409
            history = client.get(f"conversations/{chat}/messages").json()["items"]
            assert [m["role"] for m in history] == ["user","assistant","assistant","assistant"]
            assert history[2]["supersedes_message_id"] == history[1]["id"]
            assert history[3]["supersedes_message_id"] == history[2]["id"]
            assert agent.calls == 2
            checks.extend(["single question", "attempt links", "completed immutable"])
            print("Cancellation and retry passed", flush=True)
            old = create("old")
            cancel(old)
            latest = create("new")
            cancel(latest)
            assert retry(old,str(uuid4())).status_code == 409
            checks.append("stale retry rejected")
            race = create("race")
            with ThreadPoolExecutor(2) as pool:
                execution = pool.submit(client.post, "runs/"+race["id"]+"/execute",json={})
                cancellation = pool.submit(cancel,race,other)
                final = cancellation.result().json()
                reply = execution.result()
                assert reply.status_code in (200,409)
                if reply.status_code == 200:
                    assert terminal(reply) == final
            text = events(race)
            assert text.count("event: run.cancelled") + text.count("event: run.completed") == 1
            assert ("event: answer.final" in text) == (final["status"]=="completed")
            checks.append("completion race")
            failure = create("synthetic failure")
            agent.fail = True
            failed = terminal(client.post("runs/"+failure["id"]+"/execute", json={}))
            assert failed["status"] == "failed"
            assert cancel(failure).json() == failed
            retry_result = retry(failure, str(uuid4()))
            assert retry_result.status_code == 202
            assert retry_result.json()["user_message_id"] == failure["user_message_id"]
            assert retry_result.json()["retry_of_run_id"] == failure["id"]
            checks.append("retry after failure")
    finally:
        with engine.begin() as db:
            db.execute(users.delete().where(users.c.id.in_(owners)))
            assert not db.scalar(sa.select(sa.func.count()).select_from(users).where(users.c.id.in_(owners)))
        engine.dispose()
    report = dict(status="passed", checks=checks, cleanup=True)
    Path("reports/database/P3-03-cancel-retry.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    check()
