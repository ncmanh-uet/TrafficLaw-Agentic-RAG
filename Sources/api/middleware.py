"""ASGI request IDs, bounded body consumption and sanitized unexpected errors."""

import logging
from uuid import uuid4

from starlette.exceptions import HTTPException

from .errors import error_response

LOGGER = logging.getLogger(__name__)
MAX_BODY_BYTES = 64 * 1024


class RequestIdMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        async def send_with_id(message):
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), (b"x-request-id", request_id.encode())]
            await send(message)
        await self.app(scope, receive, send_with_id)


class RequestSafetyMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = scope["state"]["request_id"]
        headers = dict(scope.get("headers", []))
        if b"content-length" in headers:
            try:
                length = int(headers[b"content-length"])
                if length < 0:
                    raise ValueError
            except ValueError:
                response = error_response(request_id, 400, "INVALID_REQUEST", "Content-Length không hợp lệ.")
                return await response(scope, receive, send)
            if length > MAX_BODY_BYTES:
                response = error_response(request_id, 413, "PAYLOAD_TOO_LARGE", "Nội dung yêu cầu quá lớn.")
                return await response(scope, receive, send)
        consumed = 0
        started = False
        async def bounded_receive():
            nonlocal consumed
            message = await receive()
            if message["type"] == "http.request":
                consumed += len(message.get("body", b""))
                if consumed > MAX_BODY_BYTES:
                    raise HTTPException(status_code=413)
            return message
        async def tracked_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)
        try:
            await self.app(scope, bounded_receive, tracked_send)
        except Exception as exc:
            LOGGER.error("Unhandled API error id=%s type=%s", request_id, type(exc).__name__)
            if started:
                raise
            response = error_response(request_id, 500, "INTERNAL_ERROR", "Không thể xử lý yêu cầu.")
            await response(scope, receive, send)
