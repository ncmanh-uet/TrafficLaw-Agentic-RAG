"""Public health routes expose no dependency names, URLs or configuration."""

from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel
from starlette.responses import JSONResponse

router = APIRouter()


class HealthResponse(BaseModel):
    status: Literal["ok", "ready", "degraded", "not_ready"]
    request_id: str


@router.get("/health/live", response_model=HealthResponse)
async def live(request: Request):
    return JSONResponse({"status": "ok", "request_id": request.state.request_id},
                        headers={"Cache-Control": "no-store"})


@router.get("/health/ready", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
async def ready(request: Request):
    monitor = getattr(request.app.state, "health_monitor", None)
    status = await monitor.status() if monitor is not None else "not_ready"
    return JSONResponse({"status": status, "request_id": request.state.request_id},
                        status_code=503 if status == "not_ready" else 200,
                        headers={"Cache-Control": "no-store"})
