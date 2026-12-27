from uuid import UUID

from fastapi import Header, Request

from Sources.application.dispatcher import Dispatcher
from Sources.application.run_models import RunOperationError
from Sources.application.run_repository import RunRepository
from .temporary.identity import get_current_identity  # Removed/replaced by real auth at P5-01.


def get_repository(request: Request) -> RunRepository:
    return request.app.state.repository


def get_dispatcher(request: Request) -> Dispatcher:
    return request.app.state.dispatcher


def get_idempotency_key(idempotency_key: str | None = Header(default=None)) -> str:
    try:
        key = UUID(idempotency_key) if idempotency_key else None
    except (ValueError, AttributeError):
        key = None
    if key is None or key.version != 4:
        raise RunOperationError("INVALID_IDEMPOTENCY_KEY")
    return str(key)
