"""
src.api.routers.model
======================
GET /model_info     -- full model metadata (version, run_id, features, etc.)
GET /model_version  -- brief version/stage/algorithm
GET /experiments    -- list all MLflow experiments with run counts
"""

from __future__ import annotations

from fastapi import APIRouter

from src.api.dependencies import LoadedModelDep, MLflowDep
from src.api.models.responses import (
    ExperimentInfo,
    ExperimentsResponse,
    ModelInfoResponse,
    ModelVersionResponse,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/model", tags=["Model"])


@router.get(
    "/info",
    response_model=ModelInfoResponse,
    summary="Production model metadata",
    description=(
        "Returns the full metadata for the currently loaded Production model: "
        "name, version, algorithm, MLflow run ID, experiment name, training "
        "timestamp, feature count and names."
    ),
)
async def model_info(loaded: LoadedModelDep) -> ModelInfoResponse:
    return ModelInfoResponse(
        model_name=loaded.model_name,
        model_version=loaded.model_version,
        stage=loaded.stage,
        algorithm=loaded.algorithm,
        mlflow_run_id=loaded.mlflow_run_id,
        training_run_id=loaded.training_run_id,
        experiment_name=getattr(loaded, "experiment_name", ""),
        training_timestamp=getattr(loaded, "training_timestamp", None),
        feature_count=len(loaded.feature_names),
        feature_names=loaded.feature_names,
    )


@router.get(
    "/version",
    response_model=ModelVersionResponse,
    summary="Current model version",
    description="Returns the registered model name, version, stage, and algorithm.",
)
async def model_version(loaded: LoadedModelDep) -> ModelVersionResponse:
    return ModelVersionResponse(
        model_name=loaded.model_name,
        model_version=loaded.model_version,
        stage=loaded.stage,
        algorithm=loaded.algorithm,
        mlflow_run_id=loaded.mlflow_run_id,
    )


@router.get(
    "/experiments",
    response_model=ExperimentsResponse,
    summary="List MLflow experiments",
    description="Returns all MLflow experiments with their run counts.",
)
async def list_experiments(mlflow_manager: MLflowDep) -> ExperimentsResponse:
    client = mlflow_manager.get_client()

    experiments = client.search_experiments()
    result: list[ExperimentInfo] = []

    for exp in experiments:
        try:
            runs = client.search_runs(
                experiment_ids=[exp.experiment_id],
                max_results=1,  # we only need count estimation
            )
            # MLflow doesn't expose run count directly; use paginated search
            all_runs = client.search_runs(experiment_ids=[exp.experiment_id])
            run_count = len(all_runs)
        except Exception:
            run_count = 0

        result.append(
            ExperimentInfo(
                experiment_id=exp.experiment_id,
                name=exp.name,
                artifact_location=exp.artifact_location or "",
                lifecycle_stage=exp.lifecycle_stage,
                run_count=run_count,
            )
        )

    return ExperimentsResponse(experiments=result, total=len(result))
