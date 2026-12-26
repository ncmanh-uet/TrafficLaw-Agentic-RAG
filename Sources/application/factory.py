"""Explicit composition root; no dotenv reads, global singleton or model imports."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
import inspect
import logging
from typing import Any, Callable

from .agent_service import AgentService
from .health import ReadinessProbe
from .settings import Settings

LOGGER = logging.getLogger(__name__)


class AgentInitializationError(RuntimeError):
    pass


def _close(resource: Any) -> None:
    close = getattr(resource, "aclose", None) or getattr(resource, "close", None)
    if callable(close):
        result = close()
        if inspect.isawaitable(result):
            asyncio.run(result)


def _retriever(**kwargs):
    from Sources.rag_core.retriever import TrafficHybridRetriever
    return TrafficHybridRetriever(**kwargs)


def _generator(**kwargs):
    from Sources.rag_core.generator import LegalAnswerGenerator
    return LegalAnswerGenerator(**kwargs)


def _web_search(**kwargs):
    from Sources.agentic_rag.web_search import TavilySearchTool
    return TavilySearchTool(**kwargs)


def build_agent_service(settings: Settings, *, config: Any = None,
                        retriever_factory: Callable[..., Any] = _retriever,
                        generator_factory: Callable[..., Any] = _generator,
                        web_search_factory: Callable[..., Any] = _web_search,
                        agent_factory: Callable[..., Any] | None = None) -> AgentService:
    """Build once at the entry point, reuse, then close at process/app shutdown.

    Injected factories transfer ownership of returned components to this service.
    They allow offline tests without loading embeddings or creating SDK clients.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise AgentInitializationError("Build the synchronous agent service in a worker thread")
    settings.validate_for("agent")
    from Sources.agentic_rag import AgentConfig, AgenticRAG
    cfg = config or AgentConfig()
    build_agent = agent_factory or AgenticRAG
    resources = ExitStack()
    try:
        provider = settings.generator_provider
        api_key = getattr(settings, f"{provider}_api_key").get_secret_value()
        generator = generator_factory(provider=provider, model=settings.generator_model,
                                      api_key=api_key, max_tokens=settings.generator_max_tokens,
                                      reasoning_effort=settings.generator_reasoning_effort,
                                      request_timeout=settings.run_timeout_seconds,
                                      own_clients=True)
        resources.callback(_close, generator)
        retriever = retriever_factory(
            qdrant_url=settings.qdrant_url,
            qdrant_api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
            qdrant_host=settings.qdrant_host, qdrant_port=settings.qdrant_port,
            qdrant_timeout=min(settings.qdrant_timeout, settings.run_timeout_seconds), collection_name=settings.qdrant_collection,
            embedding_model=settings.embedding_model, enable_reranker=settings.enable_reranker,
        )
        resources.callback(_close, retriever)
        web = None
        if settings.tavily_api_key:
            web = web_search_factory(api_key=settings.tavily_api_key.get_secret_value(), config=cfg,
                                     request_timeout=min(60, settings.run_timeout_seconds))
            resources.callback(_close, web)
        agent = build_agent(retriever, generator, web, config=cfg)
        probes = (
            ReadinessProbe("embedding", lambda: retriever.is_embedding_loaded),
            ReadinessProbe("qdrant", lambda: retriever.check_collection()),
        )
        return AgentService(agent, web_search_available=web is not None,
                            readiness_probes=probes, cleanup=resources.pop_all().close)
    except Exception as exc:
        LOGGER.warning("Agent initialization failed (%s)", type(exc).__name__)
        try:
            resources.close()
        except Exception:
            LOGGER.warning("Agent initialization cleanup failed")
        raise AgentInitializationError("Unable to initialize agent components") from None
