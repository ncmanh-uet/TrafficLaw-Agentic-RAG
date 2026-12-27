"""Actual HTTP SSE over Uvicorn with a synthetic agent and isolated Supabase rows."""
from pathlib import Path
from uuid import UUID, uuid4
import json
import time

import sqlalchemy as sa

from Sources.api import streams
from Sources.application.settings import load_settings
from Sources.infrastructure.database.connection import build_database_engine
from Sources.infrastructure.database.tables import runs, users
from test.integration.check_history import server


def frames(response):
    event = {}
    for line in response.iter_lines():
        if line.startswith(":"):
            yield {"heartbeat": True}
        elif line:
            key, value = line.split(":", 1)
            event[key] = value.strip()
        elif event:
            payload = json.loads(event["data"])
            if "id" in event:
                assert event["id"] == payload["event_id"]
            yield event
            event = {}


def check():
    settings = load_settings(env_file=".env").model_copy(update={"app_env": "test"})
    owners = [uuid4(), uuid4()]
    engine = build_database_engine(settings, migration=True)
    streams.HEARTBEAT_SECONDS = .25
    streams.POLL_SECONDS = .1
    checks = []
    try:
        with server(settings, owners) as (client, agent, app):
            def create():
                chat = client.post("conversations", json={}).json()["id"]
                run = client.post(f"conversations/{chat}/runs", json={"content":"slow"},
                                  headers={"Idempotency-Key":str(uuid4())}).json()
                return "runs/"+run["id"]

            url = create()
            observe = url+"/events"
            execute = url+"/execute"
            assert client.get(observe, headers={"x-test-user":"1"}).status_code == 404
            assert client.get(observe, params={"after_event_id":"2"}).status_code == 400
            with client.stream("GET", observe) as observer:
                iterator = frames(observer)
                assert next(iterator)["event"] == "run.queued"
                assert next(iterator)["heartbeat"]
                assert agent.calls == 0
                with client.stream("POST", execute, json={}) as execution:
                    assert execution.status_code == 200
                    assert execution.headers["x-accel-buffering"] == "no"
                    execution_frames = frames(execution)
                    assert next(execution_frames)["event"] == "run.queued"
                    assert client.post(execute, json={}).status_code == 429
                    assert client.get(observe).status_code == 429
                    assert agent.started.wait(15)
                    observer.close()
                    deadline = time.monotonic()+10
                    while sum(app.state.streams.active.values()) > 1 and time.monotonic() < deadline:
                        time.sleep(.05)
                    assert client.post(execute, json={}).status_code == 409
                    assert agent.calls == 1
                    agent.release.set()
                    tail = list(execution_frames)
                    assert tail[-1]["event"] == "run.completed"
            print("Observer and duplicate checks passed", flush=True)
            checks.extend(["ownership", "heartbeat", "limit", "duplicate", "observer disconnect"])
            result = client.get(url).json()
            assert result["status"] == "completed"
            replay = list(frames(client.get(observe, headers={"Last-Event-ID":"1"})))
            assert [e["id"] for e in replay] == [str(i) for i in range(2,int(result["latest_event_id"])+1)]
            assert len({(json.loads(e["data"])["run_id"],e["id"]) for e in replay+replay}) == len(replay)
            assert not client.get(observe, params={"after_event_id":result["latest_event_id"]}).content
            assert agent.calls == 1
            checks.extend(["resume", "deduplication", "terminal EOF"])
            agent.started.clear()
            agent.release.clear()
            second = create()
            with client.stream("POST", second+"/execute", json={}) as execution:
                execution_frames = frames(execution)
                assert next(execution_frames)["event"] == "run.queued"
                assert agent.started.wait(15)
            deadline = time.monotonic()+20
            while time.monotonic() < deadline:
                failed = client.get(second).json()
                if failed["status"] == "failed":
                    break
                time.sleep(.1)
            assert failed["stop_reason"] == "INTERRUPTED"
            agent.release.set()
            assert list(frames(client.get(second+"/events")))[-1]["event"] == "run.failed"
            assert agent.calls == 2
            checks.append("execution disconnect")
            print("Replay and execution disconnect passed", flush=True)
            with engine.begin() as db:
                db.execute(runs.update().where(runs.c.owner_id == owners[0],
                           runs.c.id == UUID(result["id"])).values(
                           finished_at=sa.func.now()-sa.text("interval '8 days'"),
                           created_at=sa.func.now()-sa.text("interval '8 days'"),
                           started_at=sa.func.now()-sa.text("interval '8 days'")))
            app.state.streams.next_cleanup = 0
            expired = client.get(observe)
            assert expired.status_code == 410
            assert expired.json()["error"]["details"]["latest_event_id"] == result["latest_event_id"]
            assert client.get(url).json()["result"] == result["result"]
            assert not app.state.streams.active
            checks.extend(["retention", "snapshot", "resource release"])
    finally:
        with engine.begin() as db:
            db.execute(users.delete().where(users.c.id.in_(owners)))
            assert not db.scalar(sa.select(sa.func.count()).select_from(users).where(users.c.id.in_(owners)))
        engine.dispose()
    report = dict(status="passed", checks=checks, cleanup=True)
    Path("reports/database/P3-02-streams.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    check()
