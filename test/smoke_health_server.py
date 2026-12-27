"""Run a real loopback Uvicorn server with test-only fakes, then stop it.

Usage: python -m test.smoke_health_server
No runtime mock switch, provider calls, dotenv reads or external connections.
"""

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
from threading import Thread
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

import uvicorn

from Sources.api.app import create_app
from test.fixtures.repository import FixtureRepository
from Sources.application.settings import Settings
from test.fixtures.health_service import FakeHealthService


def main() -> int:
    service = FakeHealthService()
    app = create_app(Settings(_env_file=None, app_env="test", health_probe_timeout_seconds=0.1,
                              health_cache_ttl_seconds=0.05), repository_factory=FixtureRepository, service_factory=lambda _: service)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", access_log=False))
    failures = []
    def serve():
        try:
            asyncio.run(server.serve())
        except BaseException as exc:
            failures.append(type(exc).__name__)
    thread = Thread(target=serve, name="health-smoke-server", daemon=True)
    thread.start()
    checks = []
    port = None
    try:
        deadline = time.monotonic() + 10
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not server.started:
            raise RuntimeError("Local smoke server did not start")
        port = server.servers[0].sockets[0].getsockname()[1]
        opener = build_opener(ProxyHandler({}))  # Never send localhost requests through an environment proxy.
        def fetch(path):
            try:
                response = opener.open(f"http://127.0.0.1:{port}/api/v1/health/{path}", timeout=2)
            except HTTPError as exc:
                response = exc
            with response:
                payload = json.load(response)
                assert set(payload) == {"status", "request_id"}
                assert payload["request_id"] == response.headers["x-request-id"]
                return {"path": path, "http_status": response.status, "body": payload}
        def expect(path, http_status, status):
            deadline = time.monotonic() + 3
            while True:
                check = fetch(path)
                if check["http_status"] == http_status and check["body"]["status"] == status:
                    checks.append(check)
                    return
                if time.monotonic() >= deadline:
                    raise AssertionError("Unexpected local health response")
                time.sleep(0.03)
        expect("live", 200, "ok")
        expect("ready", 200, "ready")
        service.web_search_available = False
        expect("ready", 200, "degraded")
        service.collection_exists = False
        expect("ready", 503, "not_ready")
        expect("live", 200, "ok")
        service.collection_exists = True
        service.web_search_available = True
        expect("ready", 200, "ready")
        assert service.ask_calls == 0
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        if thread.is_alive():
            server.force_exit = True
            thread.join(timeout=2)
    if thread.is_alive() or failures or service.closed != 1 or service.closed_while_probing:
        raise RuntimeError("Local smoke server did not shut down cleanly")
    try:
        connection = socket.create_connection(("127.0.0.1", port), timeout=0.3)
    except OSError:
        port_closed = True
    else:
        connection.close()
        port_closed = False
    assert port_closed
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "host": "127.0.0.1", "port": port,
              "test_only_fakes": True, "checks": checks, "query_calls": service.ask_calls,
              "metadata_probe_calls": service.qdrant_calls, "server_stopped": True,
              "port_closed": port_closed, "service_close_count": service.closed}
    output = Path(__file__).resolve().parents[1] / "reports" / "runtime" / "P1-04-localhost-smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Local Uvicorn smoke passed: live, ready, degraded, dependency failure, recovery; server stopped and port closed.")
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
