"""
src.api.routes.health
=====================
Health-check endpoint.

GET /health returns the overall service status, database connectivity, and
application version.  It is intentionally lightweight — no authentication
required — so that load balancers and monitoring systems can probe it freely.
"""

from __future__ import annotations

import os

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from database.database import ping_database
from src.api.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
)
def health_check() -> HealthResponse:
    """
    Return service health status.

    - ``status``: ``"ok"`` if everything is healthy, ``"degraded"`` otherwise.
    - ``database``: ``"connected"`` or ``"unreachable"``.
    - ``version``: application version string.
    - ``environment``: current ``APP_ENV`` value.
    """
    db_ok = ping_database()
    overall = "ok" if db_ok else "degraded"

    return HealthResponse(
        status=overall,
        database="connected" if db_ok else "unreachable",
        version="0.1.0",
        environment=os.getenv("APP_ENV", "development"),
    )
