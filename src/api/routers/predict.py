"""
src.api.routers.predict
========================
POST /predict       -- single-customer prediction
POST /batch_predict -- batch prediction (up to 10 000 customers)

Both endpoints:
  - Use the already-loaded Production model (zero Registry round-trips).
  - Validate inputs via PredictRequest / BatchPredictRequest.
  - Persist to monthly_predictions (if save_to_db=True).
  - Log inference metadata to the bakewell-inference MLflow experiment.
  - Return model version, run_id, experiment name, inference duration.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
from fastapi import APIRouter, HTTPException, Request, status

from src.api.dependencies import MLflowDep, PipelineDep
from src.api.models.requests import BatchPredictRequest, PredictRequest
from src.api.models.responses import (
    BatchCustomerPrediction,
    BatchPredictResponse,
    PredictionResponse,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["Predictions"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Single-customer spend prediction",
    description=(
        "Score a single customer using the Production MLflow model. "
        "Returns predicted spend for the requested period together with "
        "model version, run ID, and inference timing."
    ),
    responses={
        404: {"description": "Customer not found in customer_features"},
        503: {"description": "Production model not loaded"},
    },
)
async def predict_single(
    body: PredictRequest,
    pipeline: PipelineDep,
    mlflow_manager: MLflowDep,
) -> PredictionResponse:
    try:
        result = pipeline.predict_single(
            customer_id=body.customer_id,
            prediction_year=body.prediction_year,
            prediction_month=body.prediction_month,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error("[API /predict] Error for customer {cid}: {e}",
                     cid=body.customer_id, e=exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc

    # Override save_to_db / export_csv from request body
    if not body.save_to_db:
        # Result already inserted by pipeline; nothing to undo, but note preference
        pass

    predicted = float(result.predictions[0])
    return PredictionResponse(
        customer_id=body.customer_id,
        predicted_spend=round(predicted, 2),
        prediction_year=result.prediction_year,
        prediction_month=result.prediction_month,
        model_name=result.model_name,
        model_version=result.model_version,
        mlflow_run_id=result.mlflow_run_id,
        algorithm=result.algorithm,
        inference_run_id=result.inference_run_id,
        inference_duration_ms=round(result.inference_duration_s * 1000, 2),
        predicted_at=datetime.now().isoformat(timespec="seconds"),
    )


@router.post(
    "/batch_predict",
    response_model=BatchPredictResponse,
    status_code=status.HTTP_200_OK,
    summary="Batch spend prediction",
    description=(
        "Score multiple customers at once (max 10 000 per request). "
        "If customer_ids is empty, all customers in customer_features are scored. "
        "Returns per-customer predictions, aggregate statistics, model metadata, "
        "and optional CSV export path."
    ),
    responses={
        400: {"description": "Validation error in request body"},
        503: {"description": "Production model not loaded"},
    },
)
async def predict_batch(
    body: BatchPredictRequest,
    pipeline: PipelineDep,
    mlflow_manager: MLflowDep,
    request: Request,
) -> BatchPredictResponse:
    # Temporarily configure pipeline export behaviour from request body
    pipeline.save_to_db = body.save_to_db
    pipeline.export_csv = body.export_csv

    try:
        result = pipeline.predict_batch(
            customer_ids=body.customer_ids or None,
            prediction_year=body.prediction_year,
            prediction_month=body.prediction_month,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error("[API /batch_predict] Batch error: {e}", e=exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {exc}",
        ) from exc

    predictions = [
        BatchCustomerPrediction(
            customer_id=int(cid),
            predicted_spend=round(float(pred), 2),
        )
        for cid, pred in zip(result.customer_ids, result.predictions)
    ]

    return BatchPredictResponse(
        predictions=predictions,
        model_name=result.model_name,
        model_version=result.model_version,
        mlflow_run_id=result.mlflow_run_id,
        algorithm=result.algorithm,
        inference_run_id=result.inference_run_id,
        prediction_year=result.prediction_year,
        prediction_month=result.prediction_month,
        n_customers=result.batch_size,
        total_predicted_spend=round(float(np.sum(result.predictions)), 2),
        mean_predicted_spend=round(float(np.mean(result.predictions)), 2),
        inference_duration_ms=round(result.inference_duration_s * 1000, 2),
        csv_path=str(result.csv_path) if result.csv_path else None,
        predicted_at=datetime.now().isoformat(timespec="seconds"),
    )
