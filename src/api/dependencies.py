"""
src.api.dependencies
=====================
FastAPI dependency injection providers for the Bakewell API.

All heavyweight resources (DB engine, Production model, MLflow manager) are
loaded once during application startup and stored on ``app.state``.  Endpoint
functions receive them via ``Depends()`` — no per-request re-initialisation.

Dependency tree
---------------
``get_engine``       → ``app.state.engine``          (SQLAlchemy Engine)
``get_loaded_model`` → ``app.state.loaded_model``     (LoadedModel)
``get_mlflow``       → ``app.state.mlflow_manager``   (MLflowManager)
``get_pipeline``     → builds PredictionPipeline from state
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import Engine

from src.mlflow.mlflow_manager import MLflowManager
from src.prediction.loader import LoadedModel
from src.prediction.pipeline import PredictionPipeline
from src.utils.logging import get_logger

if TYPE_CHECKING:
    pass

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# State-backed providers
# ---------------------------------------------------------------------------


def get_engine(request: Request) -> Engine:
    """Return the shared SQLAlchemy Engine from app state."""
    engine: Engine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database engine not initialised. Check startup logs.",
        )
    return engine


def get_loaded_model(request: Request) -> LoadedModel:
    """Return the Production model loaded at startup."""
    loaded: LoadedModel | None = getattr(request.app.state, "loaded_model", None)
    if loaded is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Production model is not loaded. "
                "Run 'uv run main.py evaluate run' to register a Production model, "
                "then restart the API."
            ),
        )
    return loaded


def get_mlflow(request: Request) -> MLflowManager:
    """Return the shared MLflowManager from app state."""
    manager: MLflowManager | None = getattr(request.app.state, "mlflow_manager", None)
    if manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MLflow manager not initialised.",
        )
    return manager


# ---------------------------------------------------------------------------
# Composite dependency — PredictionPipeline
# ---------------------------------------------------------------------------


def get_pipeline(
    request: Request,
    engine: Annotated[Engine, Depends(get_engine)],
    mlflow_manager: Annotated[MLflowManager, Depends(get_mlflow)],
    loaded: Annotated[LoadedModel, Depends(get_loaded_model)],
) -> PredictionPipeline:
    """
    Build a :class:`~src.prediction.pipeline.PredictionPipeline` using
    app-state resources.

    The pipeline will reuse the already-loaded model from ``app.state``
    because ``PredictionPipeline.load_model()`` checks ``_loaded_model``
    first.  We pre-populate it here to guarantee zero re-loading.

    Depends on :func:`get_loaded_model` (not a raw ``app.state`` read) so
    that a missing Production model surfaces as a clean 503 — matching the
    documented degraded-mode contract (see ``PROJECT_RULES.md`` §4) — rather
    than an unhandled ``AttributeError`` on ``None``.
    """
    cfg = request.app.state.app_config
    report_dir = getattr(cfg, "prediction", object())
    report_dir = getattr(report_dir, "report_dir", "reports/predictions")

    pipeline = PredictionPipeline(
        engine=engine,
        mlflow_manager=mlflow_manager,
        model_name=loaded.model_name,
        stage=loaded.stage,
        report_dir=report_dir,
        save_to_db=True,
        export_csv=False,   # routers control this per-request
        log_to_mlflow=True,
    )
    # Pre-inject cached model so no Registry round-trip per request
    pipeline._loaded_model = loaded
    return pipeline


# ---------------------------------------------------------------------------
# Type aliases for use in endpoint signatures
# ---------------------------------------------------------------------------

EngineDep       = Annotated[Engine,              Depends(get_engine)]
LoadedModelDep  = Annotated[LoadedModel,         Depends(get_loaded_model)]
MLflowDep       = Annotated[MLflowManager,       Depends(get_mlflow)]
PipelineDep     = Annotated[PredictionPipeline,  Depends(get_pipeline)]
