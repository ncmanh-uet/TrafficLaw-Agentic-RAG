"""P1-03 HTTP acceptance with injected identities/services, no model/network API."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
import unittest
from unittest.mock import Mock
from uuid import uuid4

from fastapi import Request
from fastapi.testclient import TestClient

from Sources.api.app import create_app
from test.fixtures.repository import FixtureRepository
from Sources.api.dependencies import get_current_identity, get_repository
from Sources.application.run_models import Identity
from Sources.application.schemas import AgentResult, Citation
from Sources.application.settings import ConfigurationError, Settings



class FakeService:
    def __init__(self, *, barrier=None, block_slow=False, fail=False, wait_seconds=10):
        self.wait_seconds = wait_seconds
        self.barrier = barrier
        self.block_slow = block_slow
        self.fail = fail
        self.started = Event()
        self.release = Event()
        self.lock = Lock()
        self.calls = self.active = self.maximum = self.closed = 0

    def ask(self, query):
        with self.lock:
            self.calls += 1; self.active += 1; self.maximum = max(self.maximum, self.active)
        try:
            self.started.set()
            if self.barrier:
                self.barrier.wait(timeout=10)
            if self.block_slow and query == "slow":
                if not self.release.wait(self.wait_seconds): raise RuntimeError("Fake worker was not released")
            if self.fail:
                raise RuntimeError("fixture-sensitive-provider-error")
            return AgentResult(status="completed", content=f"{query} [S1]", answer_status="answered",
                               sources=(Citation(source_id="S1", source_type="internal", document_id=query),),
                               stop_reason="SUCCESS", processing_time_ms=1)
        finally:
            with self.lock: self.active -= 1

    async def aclose(self):
        self.closed += 1


def make_app(service=None, **config):
    service = service or FakeService()
    app = create_app(Settings(_env_file=None, app_env="test", **config), repository_factory=FixtureRepository, service_factory=lambda _: service)
    return app, service


def new_run(client, *, query="fixture question", headers=None, key=None, conversation_id=None):
    headers = headers or {}
    if conversation_id is None:
        response = client.post("/api/v1/conversations", json={}, headers=headers)
        assert response.status_code == 201, response.text
        conversation_id = response.json()["id"]
    response = client.post(f"/api/v1/conversations/{conversation_id}/runs", json={"content": query},
                           headers={**headers, "Idempotency-Key": key or str(uuid4())})
    return response


def terminal(response):
    assert response.headers["content-type"].startswith("text/event-stream")
    return json.loads([line[6:] for line in response.text.splitlines() if line.startswith("data: ")][-1])["data"]["run"]


def execute(client, run, headers=None):
    return client.post(run["execute_url"], json={}, headers=headers or {})


def test_identities(app):
    async def identity(request: Request):
        return Identity(request.headers.get("X-Fixture-User", "owner"))
    app.dependency_overrides[get_current_identity] = identity


class ApiTests(unittest.TestCase):
    def test_lifespan_builds_once_create_read_execute_and_close(self):
        service = FakeService(); factory = Mock(return_value=service)
        app = create_app(Settings(_env_file=None, app_env="test"), repository_factory=FixtureRepository, service_factory=factory)
        with TestClient(app) as client:
            queued = new_run(client)
            self.assertEqual(queued.status_code, 202)
            run = queued.json()
            self.assertEqual(run["status"], "queued")
            self.assertIsNone(run["result"])
            self.assertEqual(run["events_url"], f"/api/v1/runs/{run['id']}/events")
            self.assertEqual(service.calls, 0)
            self.assertEqual(queued.headers["location"], f"/api/v1/runs/{run['id']}")
            self.assertEqual(client.get(queued.headers["location"]).json()["status"], "queued")
            completed = execute(client, run)
            self.assertEqual(completed.status_code, 200)
            body = terminal(completed)
            self.assertEqual(body["status"], "completed")
            self.assertEqual(body["result"]["in_reply_to_message_id"], run["user_message_id"])
            self.assertEqual(body["result"]["sources"][0]["document_id"], "fixture question")
            self.assertIsNotNone(body["total_latency_ms"])
            self.assertEqual(execute(client, run).status_code, 409)
            second = new_run(client, query="second").json()
            self.assertEqual(terminal(execute(client, second))["status"], "completed")
            factory.assert_called_once()
            self.assertEqual(service.calls, 2)
            self.assertEqual(service.closed, 0)
        self.assertEqual(service.closed, 1)

    def test_idempotency_replay_conflict_and_one_active_user_across_chats(self):
        app, service = make_app()
        with TestClient(app) as client:
            key = str(uuid4())
            first = new_run(client, key=key).json()
            with ThreadPoolExecutor(max_workers=2) as pool:
                responses = list(pool.map(lambda _: new_run(client, key=key,
                    conversation_id=first["conversation_id"]), range(2)))
            self.assertTrue(all(r.status_code == 202 and r.json()["id"] == first["id"] for r in responses))
            self.assertTrue(all(r.json()["user_message_id"] == first["user_message_id"] for r in responses))
            conflict = new_run(client, query="different", key=key, conversation_id=first["conversation_id"])
            self.assertEqual(conflict.json()["error"]["code"], "IDEMPOTENCY_CONFLICT")
            busy = new_run(client)
            self.assertEqual(busy.status_code, 409)
            self.assertEqual(busy.json()["error"]["details"]["active_run_id"], first["id"])
            self.assertEqual(service.calls, 0)

    def test_ownership_and_identity_are_server_controlled(self):
        app, _ = make_app(); test_identities(app)
        with TestClient(app) as client:
            run = new_run(client, headers={"X-Fixture-User": "alice"}).json()
            bob = {"X-Fixture-User": "bob"}
            self.assertEqual(client.get(f"/api/v1/runs/{run['id']}", headers=bob).status_code, 404)
            self.assertEqual(execute(client, run, bob).status_code, 404)
            self.assertEqual(new_run(client, conversation_id=run["conversation_id"], headers=bob).status_code, 404)
        app, _ = make_app()
        with TestClient(app) as client:
            run = new_run(client, headers={"X-Fixture-User": "ignored"}).json()
            self.assertEqual(client.get(f"/api/v1/runs/{run['id']}", headers={"X-Fixture-User": "also-ignored"}).status_code, 200)

    def test_unicode_limits_and_validation_never_echo_private_inputs(self):
        app, _ = make_app()
        with TestClient(app) as client:
            self.assertEqual(client.post("/api/v1/conversations", json={"title": "x" * 101}).status_code, 422)
            self.assertEqual(client.post("/api/v1/conversations", json={"title": "x" * 100}).status_code, 201)
            conversation = client.post("/api/v1/conversations", json={}).json()["id"]
            path = f"/api/v1/conversations/{conversation}/runs"
            for body in ({"content": " "}, {"content": "😀" * 4001},
                         {"content": "fixture", "user_id": "fixture-sensitive-value"},
                         {"content": "fixture", "model": "fixture-sensitive-value"}):
                response = client.post(path, json=body, headers={"Idempotency-Key": str(uuid4())})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], "VALIDATION_ERROR")
                self.assertNotIn("fixture-sensitive-value", response.text)
            accepted = new_run(client, query="😀" * 4000, conversation_id=conversation)
            self.assertEqual(accepted.status_code, 202)

    def test_missing_bad_idempotency_and_malformed_json(self):
        app, _ = make_app()
        with TestClient(app) as client:
            conversation = client.post("/api/v1/conversations", json={}).json()["id"]
            path = f"/api/v1/conversations/{conversation}/runs"
            for headers in ({}, {"Idempotency-Key": "not-a-key"}):
                response = client.post(path, json={"content": "fixture"}, headers=headers)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["error"]["code"], "INVALID_IDEMPOTENCY_KEY")
            malformed = client.post(path, content='{ "content": fixture-sensitive-value',
                headers={"Content-Type": "application/json", "Idempotency-Key": str(uuid4())})
            self.assertEqual(malformed.status_code, 422)
            self.assertNotIn("fixture-sensitive-value", malformed.text)

    def test_body_cap_handles_content_length_and_chunked_body(self):
        app, _ = make_app()
        with TestClient(app) as client:
            for content in (b"x" * 65537, iter([b"x" * 40000, b"x" * 40000])):
                response = client.post("/api/v1/conversations", content=content, headers={"Content-Type": "application/json"})
                self.assertEqual(response.status_code, 413)
                self.assertEqual(response.json()["error"]["code"], "PAYLOAD_TOO_LARGE")

    def test_request_id_cors_and_openapi_error_shapes(self):
        app, _ = make_app()
        with TestClient(app) as client:
            response = client.get("/api/v1/runs/missing", headers={"Origin": "http://localhost:5173", "X-Request-ID": "fixture-sensitive-value"})
            self.assertEqual(response.status_code, 404)
            self.assertEqual(response.json()["request_id"], response.headers["x-request-id"])
            self.assertNotEqual(response.headers["x-request-id"], "fixture-sensitive-value")
            self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")
            untrusted = client.get("/api/v1/runs/missing", headers={"Origin": "https://untrusted.example"})
            self.assertNotIn("access-control-allow-origin", untrusted.headers)
            preflight = client.options("/api/v1/conversations", headers={
                "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
            self.assertIn("x-request-id", preflight.headers)
            schema = client.get("/openapi.json").json()
            error_schema = schema["paths"]["/api/v1/conversations/{conversation_id}/runs"]["post"]["responses"]["422"]
            self.assertIn("ErrorEnvelope", error_schema["content"]["application/json"]["schema"]["$ref"])

    def test_generic_dependency_exception_is_sanitized(self):
        app, _ = make_app()
        class BrokenRepository:
            async def get_run(self, *args):
                raise RuntimeError("fixture-sensitive-provider-error")
        app.dependency_overrides[get_repository] = lambda: BrokenRepository()
        with TestClient(app) as client:
            response = client.get("/api/v1/runs/fixture")
            self.assertEqual(response.status_code, 500)
            self.assertNotIn("fixture-sensitive-provider-error", response.text)
            self.assertEqual(response.json()["request_id"], response.headers["x-request-id"])

    def test_agent_exception_is_failed_run_not_http_traceback(self):
        app, service = make_app(FakeService(fail=True))
        with TestClient(app) as client:
            response = execute(client, new_run(client).json())
            self.assertEqual(response.status_code, 200)
            self.assertEqual(terminal(response)["status"], "failed")
            self.assertIsNone(terminal(response)["result"])
            self.assertNotIn("fixture-sensitive-provider-error", response.text)

    def test_five_http_executions_overlap_and_keep_distinct_results(self):
        app, service = make_app(FakeService(barrier=Barrier(5))); test_identities(app)
        with TestClient(app) as client:
            requests = [(new_run(client, query=f"question-{i}", headers={"X-Fixture-User": str(i)}).json(),
                         {"X-Fixture-User": str(i)}) for i in range(5)]
            with ThreadPoolExecutor(max_workers=5) as pool:
                futures = [pool.submit(execute, client, run, headers) for run, headers in requests]
                responses = [future.result(timeout=15) for future in futures]
            self.assertEqual(service.maximum, 5)
            for i, response in enumerate(responses):
                self.assertEqual(response.status_code, 200)
                self.assertEqual(terminal(response)["result"]["sources"][0]["document_id"], f"question-{i}")

    def test_duplicate_execution_and_status_read_while_worker_is_blocked(self):
        app, service = make_app(FakeService(block_slow=True))
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
            try:
                run = new_run(client, query="slow").json()
                work = pool.submit(execute, client, run)
                self.assertTrue(service.started.wait(5))
                snapshot = client.get(f"/api/v1/runs/{run['id']}")
                self.assertEqual(snapshot.json()["status"], "running")
                self.assertEqual(execute(client, run).json()["error"]["code"], "RUN_ALREADY_RUNNING")
                self.assertEqual(service.calls, 1)
                service.release.set()
                self.assertEqual(terminal(work.result(timeout=5))["status"], "completed")
            finally:
                service.release.set()

    def test_timeout_keeps_physical_slot_until_thread_finishes_and_discards_late_result(self):
        app, service = make_app(FakeService(block_slow=True), max_active_runs=1, run_timeout_seconds=1)
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
            try:
                first = new_run(client, query="slow").json()
                timed_out = terminal(execute(client, first))
                self.assertEqual(timed_out["stop_reason"], "TIMEOUT")
                self.assertEqual(timed_out["status"], "failed")
                self.assertEqual(service.active, 1)
                second = new_run(client, query="fast").json()
                work = pool.submit(execute, client, second)
                self.assertEqual(client.get(f"/api/v1/runs/{second['id']}").json()["status"], "queued")
                self.assertEqual(service.calls, 1)
                service.release.set()
                self.assertEqual(terminal(work.result(timeout=5))["status"], "completed")
                late = client.get(f"/api/v1/runs/{first['id']}").json()
                self.assertEqual(late["stop_reason"], "TIMEOUT")
                self.assertIsNone(late["result"])
                self.assertEqual(service.maximum, 1)
            finally:
                service.release.set()

    def test_dev_guard_and_execution_mode_guard_run_before_service_factory(self):
        factory = Mock()
        for environment in ("staging", "production"):
            with self.assertRaises(ConfigurationError):
                create_app(Settings(_env_file=None, app_env=environment), repository_factory=FixtureRepository, service_factory=factory)
        with self.assertRaises(ConfigurationError):
            create_app(Settings(_env_file=None, app_env="test", execution_mode="cloud_tasks"), repository_factory=FixtureRepository, service_factory=factory)
        factory.assert_not_called()

    def test_queue_capacity_rejects_without_creating_an_extra_run(self):
        app, service = make_app(max_queued_runs=1); test_identities(app)
        with TestClient(app) as client:
            first = new_run(client, headers={"X-Fixture-User": "alice"})
            self.assertEqual(first.status_code, 202)
            overflow = new_run(client, headers={"X-Fixture-User": "bob"})
            self.assertEqual(overflow.status_code, 429)
            self.assertEqual(overflow.json()["error"]["code"], "QUEUE_FULL")
            self.assertEqual(service.calls, 0)
            self.assertEqual(terminal(execute(client, first.json(), {"X-Fixture-User": "alice"}))["status"], "completed")
            self.assertEqual(new_run(client, headers={"X-Fixture-User": "bob"}).status_code, 202)

    def test_startup_error_is_safe(self):
        app = create_app(Settings(_env_file=None, app_env="test"),
                         repository_factory=FixtureRepository, service_factory=Mock(side_effect=RuntimeError("fixture-sensitive-value")))
        with self.assertRaisesRegex(RuntimeError, "Unable to initialize API") as error:
            with TestClient(app): pass
        self.assertNotIn("fixture-sensitive-value", str(error.exception))

    def test_sse_replay_and_invalid_cursor(self):
        app, service = make_app()
        with TestClient(app) as client:
            run = new_run(client).json()
            response = execute(client, run, {"Accept": "text/event-stream"})
            self.assertEqual(terminal(response)["status"], "completed")
            url = run["events_url"]
            replay = client.get(url, headers={"Last-Event-ID": "2"})
            self.assertNotIn("event: run.started", replay.text)
            self.assertIn("event: answer.final", replay.text)
            self.assertEqual(client.get(url, params={"after_event_id":4}).content, b"")
            for cursor in ("-1", "abc", "5"):
                self.assertEqual(client.get(url, params={"after_event_id":cursor}).status_code, 400)
            self.assertEqual(client.get(url, headers={"Last-Event-ID":"1"},
                                        params={"after_event_id":2}).status_code, 400)
            self.assertEqual(service.calls, 1)
