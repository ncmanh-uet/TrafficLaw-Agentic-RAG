"""Synchronous agent facade with isolated results and explicit resource lifetime."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import logging
import re
from threading import Condition
import time
from typing import Any, Callable, Mapping, Protocol, TYPE_CHECKING
from urllib.parse import urlsplit

from .schemas import AgentResult, Citation, ServiceError

if TYPE_CHECKING:
    from .health import ReadinessProbe

LOGGER = logging.getLogger(__name__)
SOURCE_RE = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)(?:\s*[—–-]\s*[^\]\r\n]+)?\s*\]", re.IGNORECASE)


class AgentProtocol(Protocol):
    def invoke(self, query: str) -> Mapping[str, Any]: ...


class ServiceClosedError(RuntimeError):
    pass


class ResourceCleanupError(RuntimeError):
    pass


class ResultMappingError(ValueError):
    pass


@dataclass(frozen=True)
class DebugResult:
    """Opt-in local diagnostics, never the public response DTO."""

    result: AgentResult
    state: dict[str, Any]


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    return str(value).strip() or None


def _source(record: Mapping[str, Any]) -> Citation:
    url = _optional_text(record.get("url"))
    domain = None
    if url:
        parsed = urlsplit(url)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None):
            raise ResultMappingError("Invalid source URL")
        parsed.port
        domain = parsed.hostname
    locator = _optional_text(record.get("legal_locator"))
    if not locator:
        parts = [f"{label} {value}" for key, label in (("dieu", "Điều"), ("khoan", "khoản"), ("diem", "điểm"))
                 if (value := _optional_text(record.get(key))) and value != "0"]
        locator = "; ".join(parts) or None
    return Citation(
        source_id=record.get("source_id"), source_type=record.get("source_type", "internal"),
        title=_optional_text(record.get("title") or record.get("ten_van_ban")),
        url=url, domain=domain,
        document_id=_optional_text(record.get("document_id") or record.get("doc_id")),
        legal_locator=locator, effective_date=record.get("effective_date") or None,
    )


def _failed(code: str, elapsed: float, reason: str = "INTERNAL_ERROR") -> AgentResult:
    return AgentResult(status="failed", stop_reason=reason, processing_time_ms=elapsed,
                       error=ServiceError(code=code, message="Không thể hoàn tất câu trả lời. Vui lòng thử lại."))


def map_agent_state(state: Mapping[str, Any], elapsed_ms: float) -> AgentResult:
    """Allowlist output fields; never publish raw errors, evidence or traces."""
    reason = state.get("stop_reason")
    if reason == "TOOL_FAILURE":
        return _failed("TOOL_FAILURE", elapsed_ms, "TOOL_FAILURE")
    if reason not in {"SUCCESS", "INSUFFICIENT_EVIDENCE", "MAX_ITERATIONS", "MAX_TOOL_CALLS"}:
        raise ResultMappingError("Unknown terminal reason")
    raw_content = state.get("final_answer")
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise ResultMappingError("Missing terminal content")
    content = raw_content.strip()
    draft = state.get("answer_draft")
    if isinstance(draft, Mapping) and (draft.get("citation_valid") is False or draft.get("refused")):
        if reason == "SUCCESS":
            raise ResultMappingError("Unaccepted generation result")
    answer_status = "answered" if reason == "SUCCESS" else "insufficient_evidence"
    # Clarification requires a real upstream decision (P2-04), never a prose guess.
    if isinstance(draft, Mapping) and draft.get("answer_status") == "CLARIFICATION_REQUIRED":
        raise ResultMappingError("Clarification is not implemented by this agent yet")
    sources = tuple(_source(item) for item in state.get("final_sources", []))
    ids = [item.source_id for item in sources]
    if len(ids) != len(set(ids)):
        raise ResultMappingError("Duplicate source identity")
    cited = {f"S{number}" for group in SOURCE_RE.findall(content)
             for number in re.findall(r"S(\d+)", group, flags=re.IGNORECASE)}
    if not cited.issubset(ids) or (answer_status == "answered" and not cited):
        raise ResultMappingError("Unresolved citation identity")
    return AgentResult(status="completed", content=content, answer_status=answer_status,
                       sources=sources, stop_reason=reason, processing_time_ms=elapsed_ms)


class AgentService:
    """Reuse one instance per process; do not cache the last invocation state.

    Lifecycle locks protect admission/shutdown only, not the agent invocation.
    Global run slots and cancellation are implemented by later application tasks.
    """

    def __init__(self, agent: AgentProtocol, *, web_search_available: bool = False,
                 cleanup: Callable[[], None] | None = None,
                 readiness_probes: tuple[ReadinessProbe, ...] = ()):
        self._agent = agent
        self._cleanup = cleanup
        self._web_search_available = web_search_available
        self._readiness_probes = tuple(readiness_probes)
        self._condition = Condition()
        self._active = 0
        self._closing = False
        self._closed = False

    @property
    def web_search_available(self) -> bool:
        return self._web_search_available

    @property
    def is_available(self) -> bool:
        with self._condition:
            return not self._closing and not self._closed

    def readiness_probes(self) -> tuple[ReadinessProbe, ...]:
        return self._readiness_probes

    @contextmanager
    def _invocation(self):
        with self._condition:
            if self._closing or self._closed:
                raise ServiceClosedError("Agent service is closing or closed")
            self._active += 1
        try:
            yield
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()

    def _ask(self, query: str, *, debug: bool) -> AgentResult | DebugResult:
        if not isinstance(query, str) or not query.strip() or len(query.strip()) > 4000:
            raise ValueError("Query must contain 1 to 4000 Unicode code points")
        with self._invocation():
            started = time.perf_counter()
            state: Mapping[str, Any] = {}
            try:
                state = self._agent.invoke(query.strip())
            except Exception as exc:
                LOGGER.warning("Agent execution failed (%s)", type(exc).__name__)
                result = _failed("AGENT_EXECUTION_FAILED", (time.perf_counter() - started) * 1000)
            else:
                try:
                    result = map_agent_state(state, (time.perf_counter() - started) * 1000)
                except Exception as exc:
                    LOGGER.warning("Agent result rejected (%s)", type(exc).__name__)
                    result = _failed("INVALID_AGENT_RESULT", (time.perf_counter() - started) * 1000)
            if debug:
                return DebugResult(result=result, state=deepcopy(dict(state)) if isinstance(state, Mapping) else {})
            return result

    def ask(self, query: str) -> AgentResult:
        return self._ask(query, debug=False)

    def ask_debug(self, query: str) -> DebugResult:
        """For local debug only; includes internal runtime state by explicit request."""
        return self._ask(query, debug=True)

    def close(self) -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Use await service.aclose() inside an async event loop")
        with self._condition:
            if self._closing:
                self._condition.wait_for(lambda: self._closed)
                return
            self._closing = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: self._active == 0)
        try:
            if self._cleanup is not None:
                self._cleanup()
        except Exception:
            raise ResourceCleanupError("Unable to close one or more agent resources") from None
        finally:
            with self._condition:
                self._closed = True
                self._condition.notify_all()

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)

    def __enter__(self) -> "AgentService":
        with self._condition:
            if self._closing or self._closed:
                raise ServiceClosedError("Agent service is closing or closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
