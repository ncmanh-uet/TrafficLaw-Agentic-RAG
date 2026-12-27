"""Health, single-flight caching and lifecycle checks without real dependencies."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch
from threading import Event

from fastapi.testclient import TestClient
from pydantic import ValidationError

from Sources.api.app import create_app
from test.fixtures.repository import FixtureRepository
from Sources.application.agent_service import AgentService
from Sources.application.factory import build_agent_service
from Sources.application.health import ReadinessMonitor, ReadinessProbe
from Sources.application.settings import Settings
from test.fixtures.health_service import FakeHealthService


def make_health_app(service=None, **config):
    service = service or FakeHealthService()
    clock = SimpleNamespace(now=100.0)
    def monitor(*args, **kwargs):
        return ReadinessMonitor(*args, **kwargs, clock=lambda: clock.now)
    app = create_app(Settings(_env_file=None, app_env="test", **config),
                     repository_factory=FixtureRepository, service_factory=lambda _: service, monitor_factory=monitor)
    return app, service, clock


class HealthApiTests(unittest.TestCase):
    def test_liveness_has_no_probe_or_model_calls_and_public_shape_is_minimal(self):
        app, service, _ = make_health_app()
        with TestClient(app) as client:
            response = client.get("/api/v1/health/live")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["status"], "ok")
            self.assertEqual(set(response.json()), {"status", "request_id"})
            self.assertEqual(response.json()["request_id"], response.headers["x-request-id"])
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertEqual((service.embedding_calls, service.qdrant_calls, service.ask_calls), (0, 0, 0))

    def test_ready_probes_are_cached_and_expire_then_recover(self):
        app, service, clock = make_health_app()
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/v1/health/ready").json()["status"], "ready")
            service.collection_exists = False
            self.assertEqual(client.get("/api/v1/health/ready").json()["status"], "ready")
            self.assertEqual(service.qdrant_calls, 1)
            clock.now += 11
            failed = client.get("/api/v1/health/ready")
            self.assertEqual(failed.status_code, 503)
            self.assertEqual(failed.json()["status"], "not_ready")
            self.assertEqual(client.get("/api/v1/health/live").status_code, 200)
            service.collection_exists = True
            clock.now += 11
            self.assertEqual(client.get("/api/v1/health/ready").json()["status"], "ready")
            self.assertEqual(service.qdrant_calls, 3)
            self.assertEqual(service.ask_calls, 0)

    def test_missing_optional_web_is_degraded_but_missing_embedding_is_not_ready(self):
        app, service, clock = make_health_app(FakeHealthService(web_configured=False))
        with TestClient(app) as client:
            degraded = client.get("/api/v1/health/ready")
            self.assertEqual(degraded.status_code, 200)
            self.assertEqual(degraded.json()["status"], "degraded")
            service.embedding_loaded = False
            clock.now += 11
            self.assertEqual(client.get("/api/v1/health/ready").status_code, 503)

    def test_probe_error_does_not_leak_url_collection_or_credentials_in_response_or_log(self):
        app, service, _ = make_health_app()
        service.raise_probe_error = True
        with TestClient(app) as client, self.assertLogs("Sources.application.health", level="WARNING") as logs:
            response = client.get("/api/v1/health/ready")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(set(response.json()), {"status", "request_id"})
        for value in ("fixture-private-key", "private.example", "collection-name"):
            self.assertNotIn(value, response.text + " ".join(logs.output))

    def test_concurrent_health_requests_share_one_refresh(self):
        service = FakeHealthService(); service.block_probe = True
        app, _, _ = make_health_app(service, health_probe_timeout_seconds=2)
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=5) as pool:
            try:
                futures = [pool.submit(client.get, "/api/v1/health/ready") for _ in range(5)]
                self.assertTrue(service.started.wait(5))
                service.release.set()
                responses = [future.result(timeout=5) for future in futures]
                self.assertTrue(all(item.status_code == 200 for item in responses))
                self.assertEqual((service.embedding_calls, service.qdrant_calls), (1, 1))
            finally:
                service.release.set()

    def test_timeout_does_not_submit_more_work_until_physical_probe_finishes(self):
        service = FakeHealthService(); service.block_probe = True
        app, _, clock = make_health_app(service, health_probe_timeout_seconds=0.03)
        with TestClient(app) as client:
            try:
                self.assertEqual(client.get("/api/v1/health/ready").status_code, 503)
                for _ in range(4):
                    clock.now += 11
                    self.assertEqual(client.get("/api/v1/health/ready").status_code, 503)
                self.assertEqual(service.qdrant_calls, 1)
                self.assertEqual(service.embedding_calls, 1)
                self.assertEqual(client.get("/api/v1/health/live").status_code, 200)
                service.block_probe = False
                service.release.set()
                self.assertTrue(service.finished.wait(5))
                app.state.health_monitor._physical.result(timeout=5)
                clock.now += 11
                self.assertEqual(client.get("/api/v1/health/ready").json()["status"], "ready")
                self.assertEqual(service.qdrant_calls, 2)
                self.assertEqual(service.max_active_probes, 1)
            finally:
                service.release.set()

    def test_stopping_and_closed_service_override_cached_ready(self):
        app, service, _ = make_health_app()
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/v1/health/ready").status_code, 200)
            app.state.health_monitor.mark_stopping()
            self.assertEqual(client.get("/api/v1/health/ready").status_code, 503)
            self.assertEqual(client.get("/api/v1/health/live").status_code, 200)
            self.assertEqual(service.qdrant_calls, 1)

    def test_shutdown_drains_probe_before_service_client_is_closed(self):
        service = FakeHealthService(); service.block_probe = True
        app, _, _ = make_health_app(service, health_probe_timeout_seconds=0.03)
        client = TestClient(app)
        client.__enter__()
        try:
            self.assertEqual(client.get("/api/v1/health/ready").status_code, 503)
            with ThreadPoolExecutor(max_workers=1) as pool:
                closing = pool.submit(client.__exit__, None, None, None)
                try:
                    time.sleep(0.03)
                    self.assertFalse(closing.done())
                    self.assertEqual(service.closed, 0)
                finally:
                    service.release.set()
                closing.result(timeout=5)
        finally:
            service.release.set()
        self.assertEqual(service.closed, 1)
        self.assertFalse(service.closed_while_probing)

    def test_missing_probe_contract_fails_closed_not_a_fake_healthy_dependency(self):
        service = AgentService(Mock())
        app, _, _ = make_health_app(service)
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/v1/health/live").status_code, 200)
            self.assertEqual(client.get("/api/v1/health/ready").status_code, 503)

    def test_five_occupied_agent_slots_do_not_make_readiness_false(self):
        from test.unit.test_api import FakeService, execute, new_run, test_identities
        blocking = FakeService(block_slow=True)
        health_service = FakeHealthService()
        blocking.readiness_probes = health_service.readiness_probes
        blocking.is_available = True
        blocking.web_search_available = True
        app, _, _ = make_health_app(blocking); test_identities(app)
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=5) as pool:
            try:
                runs = [(new_run(client, query="slow", headers={"X-Fixture-User": str(i)}).json(),
                         {"X-Fixture-User": str(i)}) for i in range(5)]
                futures = [pool.submit(execute, client, run, headers) for run, headers in runs]
                deadline = time.monotonic() + 5
                while blocking.active < 5 and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(blocking.active, 5)
                self.assertEqual(client.get("/api/v1/health/ready").json()["status"], "ready")
                self.assertEqual(client.get("/api/v1/health/live").status_code, 200)
                blocking.release.set()
                for future in futures: self.assertEqual(future.result(timeout=5).status_code, 200)
            finally:
                blocking.release.set()

    def test_real_factory_missing_key_fails_startup_without_a_provider_call(self):
        app = create_app(Settings(_env_file=None, app_env="test", anthropic_api_key=None), repository_factory=FixtureRepository)
        with self.assertRaisesRegex(RuntimeError, "Unable to initialize API"):
            with TestClient(app): pass

    def test_database_probe_fails_times_out_recovers_and_disposes(self):
        from unittest.mock import MagicMock, patch
        from threading import Event
        from Sources.infrastructure.database.repository import PostgresRunRepository
        engine = MagicMock()
        gate = Event()
        clock = SimpleNamespace(now=1.0)
        with patch("Sources.infrastructure.database.repository.build_database_engine", return_value=engine):
            app = create_app(Settings(_env_file=None, app_env="test", health_probe_timeout_seconds=.1),
                             service_factory=lambda _: FakeHealthService(),
                             monitor_factory=lambda *a, **k: ReadinessMonitor(*a, **k, clock=lambda: clock.now))
            with TestClient(app) as client:
                self.assertIsInstance(app.state.repository, PostgresRunRepository)
                engine.connect.side_effect = RuntimeError("sensitive")
                self.assertEqual(client.get("/api/v1/health/ready").status_code, 503)
                clock.now += 11
                engine.connect.side_effect = None
                engine.connect.return_value.__enter__.return_value.scalar.return_value = 5
                execute = engine.connect.return_value.__enter__.return_value.execute
                execute.side_effect = lambda *_: gate.wait(3)
                try:
                    self.assertEqual(client.get("/api/v1/health/ready").status_code, 503)
                    self.assertEqual(client.get("/api/v1/health/live").status_code, 200)
                finally:
                    gate.set()
                execute.side_effect = None
                for _ in range(20):
                    clock.now += 11
                    if client.get("/api/v1/health/ready").status_code == 200:
                        break
                    time.sleep(.02)
                else:
                    self.fail("Database readiness did not recover")
            engine.dispose.assert_called_once()

    def test_new_repository_dependency_registers_a_real_probe_contract(self):

        class ProbeRepository(FixtureRepository):
            database_ok = False
            def readiness_probes(self):
                return (ReadinessProbe("database", lambda: self.database_ok),)
        service = FakeHealthService()
        clock = SimpleNamespace(now=100.0)
        app = create_app(Settings(_env_file=None, app_env="test"), service_factory=lambda _: service,
                         repository_factory=ProbeRepository,
                         monitor_factory=lambda *a, **k: ReadinessMonitor(*a, **k, clock=lambda: clock.now))
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/v1/health/ready").status_code, 503)
            app.state.repository.database_ok = True
            clock.now += 11
            self.assertEqual(client.get("/api/v1/health/ready").json()["status"], "ready")


class ProbeCompositionTests(unittest.TestCase):
    def test_probe_configuration_is_validated_without_opening_dependencies(self):
        self.assertEqual(Settings().health_probe_timeout_seconds, 3)
        self.assertEqual(Settings().health_cache_ttl_seconds, 10)
        for override in ({"health_probe_timeout_seconds": 0}, {"health_cache_ttl_seconds": float("inf")}):
            with self.assertRaises(ValidationError): Settings(**override)
        with self.assertRaises(ValueError): ReadinessProbe("https://private.example", lambda: True)
        probe = ReadinessProbe("same", lambda: True)
        with self.assertRaises(ValueError):
            ReadinessMonitor((probe, probe), service_available=lambda: True, web_configured=lambda: True)

    def test_optional_probe_failure_is_degraded(self):
        async def check():
            probes = (ReadinessProbe("required", lambda: True), ReadinessProbe("optional", lambda: False, required=False))
            monitor = ReadinessMonitor(probes, service_available=lambda: True, web_configured=lambda: True)
            monitor.mark_started()
            try:
                self.assertEqual(await monitor.status(), "degraded")
            finally:
                await monitor.aclose()
        asyncio.run(check())

    def test_cancelled_http_waiter_does_not_cancel_the_shared_refresh(self):
        started, release = Event(), Event()
        calls = 0
        def check():
            nonlocal calls
            calls += 1
            started.set()
            if not release.wait(5): raise AssertionError("Fixture not released")
            return True
        async def verify():
            monitor = ReadinessMonitor((ReadinessProbe("required", check),),
                                      service_available=lambda: True, web_configured=lambda: True)
            monitor.mark_started()
            try:
                first = asyncio.create_task(monitor.status())
                self.assertTrue(await asyncio.to_thread(started.wait, 5))
                second = asyncio.create_task(monitor.status())
                first.cancel()
                with self.assertRaises(asyncio.CancelledError): await first
                release.set()
                self.assertEqual(await second, "ready")
                self.assertEqual(calls, 1)
            finally:
                release.set()
                await monitor.aclose()
        asyncio.run(verify())

    def test_factory_wires_real_retriever_metadata_methods_not_query_or_encode(self):
        retriever = SimpleNamespace(is_embedding_loaded=True, check_collection=Mock(return_value=True), close=Mock())
        service = build_agent_service(Settings(_env_file=None, anthropic_api_key="fixture-key", tavily_api_key=None),
            generator_factory=lambda **_: SimpleNamespace(close=Mock()),
            retriever_factory=lambda **_: retriever,
            agent_factory=lambda *a, **k: Mock())
        try:
            probes = {probe.name: probe for probe in service.readiness_probes()}
            self.assertEqual(set(probes), {"embedding", "qdrant"})
            self.assertTrue(probes["embedding"].check())
            self.assertTrue(probes["qdrant"].check())
            retriever.check_collection.assert_called_once_with()
            self.assertTrue(service.is_available)
        finally:
            service.close()
        self.assertFalse(service.is_available)

    def test_probe_without_required_dependencies_cannot_report_ready(self):
        async def check():
            monitor = ReadinessMonitor((), service_available=lambda: True, web_configured=lambda: True)
            monitor.mark_started()
            try:
                self.assertEqual(await monitor.status(), "not_ready")
            finally:
                await monitor.aclose()
        asyncio.run(check())

    def test_retriever_metadata_probe_does_not_encode_or_query(self):
        from Sources.rag_core.retriever import TrafficHybridRetriever
        retriever = object.__new__(TrafficHybridRetriever)
        retriever.model = Mock()
        retriever.client = Mock()
        retriever.collection_name = "fixture-private-collection"
        retriever.client.get_collection.return_value = object()
        self.assertTrue(retriever.is_embedding_loaded)
        self.assertTrue(retriever.check_collection())
        retriever.client.get_collection.assert_called_once_with(collection_name="fixture-private-collection")
        retriever.model.encode.assert_not_called()
        retriever.client.query_points.assert_not_called()
        retriever.model = None
        self.assertFalse(retriever.is_embedding_loaded)


if __name__ == "__main__":
    unittest.main()
