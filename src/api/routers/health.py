"""
src.api.routers.health
=======================
GET /     -- root / welcome
GET /health -- component health check (DB, MLflow, model)
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Request
from sqlalchemy import text

from src.api.models.responses import ComponentHealth, HealthResponse, RootResponse
from src.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["Health"])


@router.get(
    "/",
    response_model=RootResponse,
    summary="API root",
    description="Returns API name, version, and a link to Swagger docs.",
)
async def root() -> RootResponse:
    return RootResponse(
        name="Bakewell Customer Spend Intelligence API",
        version="0.1.0",
        status="ok",
        docs="/docs",
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description=(
        "Checks liveness of all critical components: "
        "MySQL database, MLflow tracking server, and loaded Production model."
    ),
)
async def health_check(request: Request) -> HealthResponse:
    components: dict[str, ComponentHealth] = {}
    overall = "ok"

    # ── Database ─────────────────────────────────────────────────────────────
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        components["database"] = ComponentHealth(status="error", detail="Engine not initialised")
        overall = "degraded"
    else:
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            components["database"] = ComponentHealth(status="ok")
        except Exception as exc:
            components["database"] = ComponentHealth(status="error", detail=str(exc)[:120])
            overall = "degraded"

    # ── MLflow ───────────────────────────────────────────────────────────────
    mlflow_manager = getattr(request.app.state, "mlflow_manager", None)
    if mlflow_manager is None:
        components["mlflow"] = ComponentHealth(status="error", detail="Manager not initialised")
        overall = "degraded"
    else:
        try:
            client = mlflow_manager.get_client()
            client.search_experiments(max_results=1)
            components["mlflow"] = ComponentHealth(status="ok")
        except Exception as exc:
            components["mlflow"] = ComponentHealth(status="error", detail=str(exc)[:120])
            overall = "degraded"

    # ── Model ─────────────────────────────────────────────────────────────────
    loaded = getattr(request.app.state, "loaded_model", None)
    if loaded is None:
        components["model"] = ComponentHealth(
            status="error", detail="No Production model loaded"
        )
        overall = "degraded"
    else:
        components["model"] = ComponentHealth(
            status="ok",
            detail=f"{loaded.model_name} v{loaded.model_version} ({loaded.algorithm})",
        )

    return HealthResponse(
        status=overall,
        components=components,
        timestamp=datetime.now(),
    )
