"""
src.api.main
=============
FastAPI application factory for the Bakewell Customer Spend Intelligence API.

Startup (lifespan)
------------------
1. Load Hydra config.
2. Create SQLAlchemy engine (MySQL).
3. Initialise MLflowManager.
4. Load the Production model from the MLflow Registry via
   ``ProductionModelLoader``.  The app refuses to start if no Production
   model exists — run ``uv run main.py evaluate run`` first.
5. Store engine + model + mlflow_manager on ``app.state``.

All per-request resources are injected via ``src.api.dependencies``.

Run
---
::

    uv run uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

Swagger UI:  http://localhost:8000/docs
ReDoc:       http://localhost:8000/redoc
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.api.middleware.logging import RequestLoggingMiddleware
from src.api.models.responses import ErrorResponse
from src.api.routers import customers, health, model, predict
from src.utils.logging import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — startup + shutdown
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context.

    Everything before ``yield`` runs at startup; everything after runs at
    shutdown.  Heavy resources (DB, model) are attached to ``app.state`` and
    cleaned up on exit.
    """
    logger.info("[API] Starting up Bakewell API...")

    # ── 1. Hydra config ───────────────────────────────────────────────────
    from pathlib import Path
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[2] / "config"),
        version_base="1.3",
    ):
        cfg = compose(config_name="config")
    app.state.app_config = cfg

    # ── 2. Database engine ───────────────────────────────────────────────
    from src.database.connection import create_engine_from_config
    engine = create_engine_from_config(cfg.database)
    app.state.engine = engine
    logger.info("[API] Database engine ready.")

    # ── 3. MLflow manager ────────────────────────────────────────────────
    from src.mlflow.mlflow_manager import MLflowConfig, MLflowManager
    mlflow_cfg = MLflowConfig.from_hydra(cfg.mlflow)
    mlflow_manager = MLflowManager(mlflow_cfg)
    mlflow_manager.initialize()
    app.state.mlflow_manager = mlflow_manager
    logger.info("[API] MLflow manager initialised (tracking_uri={uri}).",
                uri=mlflow_cfg.tracking_uri)

    # ── 4. Load Production model ─────────────────────────────────────────
    from src.prediction.loader import ProductionModelLoader
    try:
        loader = ProductionModelLoader(
            manager=mlflow_manager,
            model_name=mlflow_cfg.registered_model_name,
            stage="Production",
        )
        loaded = loader.load()
        app.state.loaded_model = loaded
        logger.info(
            "[API] Production model loaded: {name} v{ver} ({algo}, {n} features).",
            name=loaded.model_name,
            ver=loaded.model_version,
            algo=loaded.algorithm,
            n=len(loaded.feature_names),
        )
    except Exception as exc:
        logger.error(
            "[API] FAILED to load Production model: {e}. "
            "API will start in degraded mode — /predict endpoints will return 503.",
            e=exc,
        )
        app.state.loaded_model = None

    logger.info("[API] Startup complete. Serving at http://0.0.0.0:8000")
    yield

    # ── Shutdown ──────────────────────────────────────────────────────────
    logger.info("[API] Shutting down. Disposing database engine.")
    if hasattr(app.state, "engine") and app.state.engine is not None:
        app.state.engine.dispose()


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    _app = FastAPI(
        title="Bakewell Customer Spend Intelligence API",
        description=(
            "Production REST API for customer spend prediction.\n\n"
            "The Production model is loaded from the MLflow Model Registry at "
            "startup. Use `POST /predict` for single-customer and "
            "`POST /batch_predict` for bulk scoring.\n\n"
            "**Prerequisites**: Run `uv run main.py evaluate run` to train, "
            "evaluate, and register a Production model before starting the API."
        ),
        version="0.1.0",
        contact={
            "name": "Bakewell Engineering",
            "email": "engineering@bakewell.io",
        },
        license_info={"name": "MIT"},
        openapi_tags=[
            {"name": "Health",       "description": "Liveness and readiness probes."},
            {"name": "Model",        "description": "MLflow model metadata and experiments."},
            {"name": "Customers",    "description": "Customer feature data."},
            {"name": "Predictions",  "description": "Single and batch spend predictions."},
        ],
        lifespan=lifespan,
    )

    # ── CORS ──────────────────────────────────────────────────────────────
    _app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request logging ───────────────────────────────────────────────────
    _app.add_middleware(RequestLoggingMiddleware)

    # ── Routers ───────────────────────────────────────────────────────────
    _app.include_router(health.router)
    _app.include_router(model.router)
    _app.include_router(customers.router)
    _app.include_router(predict.router)

    # ── Exception handlers ────────────────────────────────────────────────
    @_app.exception_handler(ValidationError)
    async def pydantic_validation_error(
        request: Request, exc: ValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorResponse(
                error="ValidationError",
                detail=str(exc),
                path=str(request.url.path),
            ).model_dump(mode="json"),
        )

    @_app.exception_handler(ValueError)
    async def value_error_handler(
        request: Request, exc: ValueError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error="ValueError",
                detail=str(exc),
                path=str(request.url.path),
            ).model_dump(mode="json"),
        )

    @_app.exception_handler(RuntimeError)
    async def runtime_error_handler(
        request: Request, exc: RuntimeError
    ) -> JSONResponse:
        logger.error("[API] RuntimeError on {path}: {e}", path=request.url.path, e=exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="RuntimeError",
                detail=str(exc),
                path=str(request.url.path),
            ).model_dump(mode="json"),
        )

    @_app.exception_handler(Exception)
    async def generic_error_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.error("[API] Unhandled error on {path}: {e}", path=request.url.path, e=exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error=type(exc).__name__,
                detail=str(exc),
                path=str(request.url.path),
            ).model_dump(mode="json"),
        )

    return _app


# The ASGI app instance — imported by uvicorn
app = create_app()
