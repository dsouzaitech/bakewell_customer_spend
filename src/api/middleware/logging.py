"""
src.api.middleware.logging
===========================
Structured request/response logging middleware for the Bakewell API.

``RequestLoggingMiddleware``
    Starlette ``BaseHTTPMiddleware`` that logs every request with:
        - method, path, query string
        - client IP
        - HTTP status code
        - response time (ms)
        - request ID (X-Request-ID header, auto-generated if absent)

    Adds ``X-Request-ID`` and ``X-Response-Time-ms`` to every response so
    clients can correlate logs without inspecting the server.

    Skips structured logging for ``/health`` and ``/`` (health-check spam).
"""

from __future__ import annotations

import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from src.utils.logging import get_logger

logger = get_logger(__name__)

_SKIP_PATHS = {"/", "/health", "/favicon.ico"}


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log every HTTP request with timing and request ID."""

    async def dispatch(self, request: Request, call_next: object) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        t_start = time.perf_counter()

        response: Response = await call_next(request)  # type: ignore[operator]

        duration_ms = (time.perf_counter() - t_start) * 1000
        response.headers["X-Request-ID"]       = request_id
        response.headers["X-Response-Time-ms"] = f"{duration_ms:.1f}"

        if request.url.path not in _SKIP_PATHS:
            logger.info(
                "[API] {method} {path} -> {status} ({ms:.1f}ms) [{rid}]",
                method=request.method,
                path=request.url.path
                + (f"?{request.url.query}" if request.url.query else ""),
                status=response.status_code,
                ms=duration_ms,
                rid=request_id,
            )

        return response
