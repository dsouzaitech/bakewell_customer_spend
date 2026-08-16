"""
src.api.models.responses
=========================
Pydantic v2 response schemas for the Bakewell FastAPI service.

All models use ``model_config = ConfigDict(...)`` (Pydantic v2 style).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Root / meta
# ---------------------------------------------------------------------------


class RootResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "Bakewell Customer Spend Intelligence API",
                "version": "0.1.0",
                "status": "ok",
                "docs": "/docs",
            }
        }
    )

    name: str
    version: str
    status: str
    docs: str


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class ComponentHealth(BaseModel):
    status: str = Field(description="'ok' or 'error'")
    detail: str = ""


class HealthResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "ok",
                "components": {
                    "database": {"status": "ok", "detail": ""},
                    "mlflow": {"status": "ok", "detail": ""},
                    "model": {"status": "ok", "detail": "Production v3"},
                },
                "timestamp": "2025-03-01T12:00:00",
            }
        }
    )

    status: str = Field(description="Overall health: 'ok' or 'degraded'")
    components: dict[str, ComponentHealth]
    timestamp: datetime


# ---------------------------------------------------------------------------
# Model info
# ---------------------------------------------------------------------------


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model_name": "bakewell-spend-predictor",
                "model_version": "3",
                "stage": "Production",
                "algorithm": "XGBoost",
                "mlflow_run_id": "abc123",
                "experiment_name": "bakewell-spend-intelligence",
                "training_timestamp": "2025-03-01T10:00:00",
                "feature_count": 18,
                "feature_names": ["recency_days", "frequency_30d"],
            }
        }
    )

    model_name: str
    model_version: str
    stage: str
    algorithm: str
    mlflow_run_id: str
    training_run_id: str | None
    experiment_name: str
    training_timestamp: str | None
    feature_count: int
    feature_names: list[str]


class ModelVersionResponse(BaseModel):
    model_name: str
    model_version: str
    stage: str
    algorithm: str
    mlflow_run_id: str


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


class ExperimentInfo(BaseModel):
    experiment_id: str
    name: str
    artifact_location: str
    lifecycle_stage: str
    run_count: int = 0


class ExperimentsResponse(BaseModel):
    experiments: list[ExperimentInfo]
    total: int


# ---------------------------------------------------------------------------
# Customers
# ---------------------------------------------------------------------------


class CustomerSummary(BaseModel):
    customer_id: int
    feature_date: str | None = None
    recency_days: float | None = None
    total_spend_90d: float | None = None
    rfm_monetary_score: float | None = None


class CustomersResponse(BaseModel):
    customers: list[CustomerSummary]
    total: int
    page: int
    page_size: int


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------


class PredictionResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "customer_id": 1001,
                "predicted_spend": 342.50,
                "prediction_year": 2025,
                "prediction_month": 3,
                "model_name": "bakewell-spend-predictor",
                "model_version": "3",
                "mlflow_run_id": "abc123",
                "algorithm": "XGBoost",
                "inference_run_id": "20250301T120000",
                "inference_duration_ms": 12.4,
                "predicted_at": "2025-03-01T12:00:00",
            }
        }
    )

    customer_id: int
    predicted_spend: float = Field(description="Predicted spend in £")
    prediction_year: int
    prediction_month: int
    model_name: str
    model_version: str
    mlflow_run_id: str
    algorithm: str
    inference_run_id: str
    inference_duration_ms: float
    predicted_at: str


class BatchCustomerPrediction(BaseModel):
    customer_id: int
    predicted_spend: float


class BatchPredictResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "predictions": [
                    {"customer_id": 1001, "predicted_spend": 342.50},
                    {"customer_id": 1002, "predicted_spend": 198.00},
                ],
                "model_name": "bakewell-spend-predictor",
                "model_version": "3",
                "mlflow_run_id": "abc123",
                "algorithm": "XGBoost",
                "inference_run_id": "20250301T120000",
                "prediction_year": 2025,
                "prediction_month": 3,
                "n_customers": 2,
                "total_predicted_spend": 540.50,
                "mean_predicted_spend": 270.25,
                "inference_duration_ms": 45.2,
                "csv_path": None,
                "predicted_at": "2025-03-01T12:00:00",
            }
        }
    )

    predictions: list[BatchCustomerPrediction]
    model_name: str
    model_version: str
    mlflow_run_id: str
    algorithm: str
    inference_run_id: str
    prediction_year: int
    prediction_month: int
    n_customers: int
    total_predicted_spend: float
    mean_predicted_spend: float
    inference_duration_ms: float
    csv_path: str | None
    predicted_at: str


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "error": "ValidationError",
                "detail": "customer_id must be > 0",
                "path": "/predict",
                "timestamp": "2025-03-01T12:00:00",
            }
        }
    )

    error: str
    detail: str
    path: str = ""
    timestamp: datetime = Field(default_factory=datetime.now)
