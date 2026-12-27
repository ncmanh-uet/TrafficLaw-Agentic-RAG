"""Stateful fake probes/service for ASGI and actual localhost Uvicorn tests."""

from threading import Event, Lock

from Sources.application.health import ReadinessProbe
from Sources.application.schemas import AgentResult


class FakeHealthService:
    def __init__(self, *, web_configured=True):
        self.web_search_available = web_configured
        self.embedding_loaded = True
        self.collection_exists = True
        self.raise_probe_error = False
        self.block_probe = False
        self.started = Event()
        self.release = Event()
        self.finished = Event()
        self.lock = Lock()
        self.embedding_calls = self.qdrant_calls = self.ask_calls = self.closed = 0
        self.active_probes = self.max_active_probes = 0
        self.closed_while_probing = False

    @property
    def is_available(self):
        return self.closed == 0

    def _embedding(self):
        self.embedding_calls += 1
        return self.embedding_loaded

    def _collection(self):
        with self.lock:
            self.qdrant_calls += 1
            self.active_probes += 1
            self.max_active_probes = max(self.max_active_probes, self.active_probes)
        try:
            self.started.set()
            if self.block_probe and not self.release.wait(10):
                raise TimeoutError("Fixture probe was not released")
            if self.raise_probe_error:
                raise RuntimeError("fixture-private-key https://private.example/collection-name")
            return self.collection_exists
        finally:
            with self.lock:
                self.active_probes -= 1
            self.finished.set()

    def readiness_probes(self):
        return (ReadinessProbe("embedding", self._embedding), ReadinessProbe("qdrant", self._collection))

    def ask(self, query):
        self.ask_calls += 1
        return AgentResult(status="completed", answer_status="insufficient_evidence", content="Fixture response.",
                           stop_reason="INSUFFICIENT_EVIDENCE", processing_time_ms=1)

    async def aclose(self):
        self.closed_while_probing = self.active_probes != 0
        self.closed += 1
