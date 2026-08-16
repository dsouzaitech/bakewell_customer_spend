"""
src.api.schemas.health
======================
Pydantic v2 schemas for the health-check endpoint.
"""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str
    database: str
    version: str
    environment: str
