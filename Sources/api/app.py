"""Application factory and owned process lifetime (development/test only for now)."""

import asyncio
from contextlib import asynccontextmanager
import logging
from typing import Callable

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware

from Sources.application.dispatcher import DirectDispatcher
from Sources.application.factory import build_agent_service
from Sources.application.health import ReadinessMonitor
from Sources.application.run_executor import AnswerService, RunExecutor
from Sources.application.run_models import RunOperationError
from Sources.application.run_repository import RunRepository
from Sources.application.settings import ConfigurationError, Settings, load_settings
from Sources.infrastructure.database.repository import PostgresRunRepository
from . import errors
from .health import router as health_router
from .middleware import RequestIdMiddleware, RequestSafetyMiddleware
from .routes import router
from .streams import StreamLimits, router as stream_router

LOGGER = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, *,
               service_factory: Callable[[Settings], AnswerService] = build_agent_service,
               repository_factory: Callable[[Settings], RunRepository] = PostgresRunRepository,
               monitor_factory: Callable[..., ReadinessMonitor] = ReadinessMonitor) -> FastAPI:
    config = settings if settings is not None else load_settings()
    # Delete this development-only bootstrap with the real DB/auth migration;
    # there is deliberately no flag permitting anonymous staging/production.
    if config.app_env not in {"development", "test"}:
        raise ConfigurationError("P1 API requires development/test until real authentication is installed")
    if config.execution_mode != "direct":
        raise ConfigurationError("P1 API supports direct execution only; Cloud Tasks arrives at P7-06")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        repository = None
        service = None
        executor = None
        monitor = None
        async def drain_resources():
            try:
                if executor is not None:
                    await executor.drain()
            finally:
                try:
                    if monitor is not None:
                        await monitor.aclose()
                finally:
                    try:
                        if service is not None:
                            await service.aclose()
                    finally:
                        if hasattr(repository, "aclose"):
                            await repository.aclose()

        async def close_resources():
            if executor is not None:
                await executor.aclose()
                if executor.busy:
                    # Logical shutdown has finished. Keep resources owned until
                    # physical workers settle, without extending the ASGI grace.
                    app.state.cleanup_task = asyncio.create_task(drain_resources())
                    return
            await drain_resources()

        try:
            repository = repository_factory(config)
            await repository.recover()
            await repository.purge_events()
            app.state.streams = StreamLimits()
            service = await asyncio.to_thread(service_factory, config)
            executor = RunExecutor(service, repository, config)
            probes = []
            for component in (service, repository):
                provider = getattr(component, "readiness_probes", None)
                if callable(provider):
                    probes.extend(provider())
            monitor = monitor_factory(
                tuple(probes),
                service_available=lambda: getattr(service, "is_available", False) is True,
                web_configured=lambda: getattr(service, "web_search_available", False) is True,
                timeout_seconds=config.health_probe_timeout_seconds,
                cache_seconds=config.health_cache_ttl_seconds,
            )
            app.state.settings = config
            app.state.repository = repository
            app.state.dispatcher = DirectDispatcher(executor)
            app.state.health_monitor = monitor
            monitor.mark_started()
        except Exception as exc:
            await close_resources()
            LOGGER.error("API startup failed (%s)", type(exc).__name__)
            raise RuntimeError("Unable to initialize API application") from None
        try:
            yield
        finally:
            monitor.mark_stopping()
            await close_resources()

    app = FastAPI(title="TrafficRAG API", version="0.1.0", debug=False, lifespan=lifespan)
    app.add_exception_handler(RunOperationError, errors.operation_error)
    app.add_exception_handler(RequestValidationError, errors.validation_error)
    app.add_exception_handler(HTTPException, errors.http_error)
    app.add_middleware(RequestSafetyMiddleware)
    app.add_middleware(CORSMiddleware, allow_origins=list(config.cors_allow_origins),
                       allow_credentials=False,
                       allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                       allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "Last-Event-ID"],
                       expose_headers=["X-Request-ID", "Location"])
    app.add_middleware(RequestIdMiddleware)
    app.include_router(router, prefix=config.api_prefix)
    app.include_router(health_router, prefix=config.api_prefix)
    app.include_router(stream_router, prefix=config.api_prefix)
    return app
