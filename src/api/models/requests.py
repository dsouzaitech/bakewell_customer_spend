"""
src.api.models.requests
========================
Pydantic v2 request schemas for the Bakewell FastAPI service.

All models use ``model_config = ConfigDict(...)`` (Pydantic v2 style).
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictRequest(BaseModel):
    """
    Single-customer prediction request.

    Attributes
    ----------
    customer_id:
        The customer to score.  Must be a positive integer.
    prediction_year:
        Optional target year.  Defaults to next calendar month's year.
    prediction_month:
        Optional target month (1-12).  Defaults to next calendar month.
    save_to_db:
        Persist the prediction to ``monthly_predictions``.  Default True.
    export_csv:
        Write a CSV report to ``reports/predictions/``.  Default False
        (single predictions rarely need a file export).
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "customer_id": 1001,
                "prediction_year": 2025,
                "prediction_month": 3,
                "save_to_db": True,
                "export_csv": False,
            }
        },
    )

    customer_id: Annotated[int, Field(gt=0, description="Customer ID (must be > 0)")]
    prediction_year: Annotated[
        int | None,
        Field(None, ge=2000, le=2100, description="Prediction label year"),
    ] = None
    prediction_month: Annotated[
        int | None,
        Field(None, ge=1, le=12, description="Prediction label month (1-12)"),
    ] = None
    save_to_db: bool = True
    export_csv: bool = False

    @field_validator("prediction_month")
    @classmethod
    def month_needs_year(cls, v: int | None, info: object) -> int | None:
        if v is not None:
            data = info.data if hasattr(info, "data") else {}
            if data.get("prediction_year") is None:
                raise ValueError(
                    "prediction_year must be provided when prediction_month is set."
                )
        return v


class BatchPredictRequest(BaseModel):
    """
    Batch prediction request — score multiple customers at once.

    Attributes
    ----------
    customer_ids:
        List of customer IDs to score.  Empty list scores ALL customers.
        Maximum 10 000 IDs per request.
    prediction_year:
        Optional target year.
    prediction_month:
        Optional target month (1-12).
    save_to_db:
        Persist predictions to ``monthly_predictions``.  Default True.
    export_csv:
        Write CSV reports to ``reports/predictions/``.  Default True.
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "customer_ids": [1001, 1002, 1003],
                "prediction_year": 2025,
                "prediction_month": 3,
                "save_to_db": True,
                "export_csv": True,
            }
        },
    )

    customer_ids: Annotated[
        list[int],
        Field(
            default_factory=list,
            max_length=10_000,
            description="Customer IDs to score. Empty = score all customers.",
        ),
    ]
    prediction_year: int | None = Field(None, ge=2000, le=2100)
    prediction_month: int | None = Field(None, ge=1, le=12)
    save_to_db: bool = True
    export_csv: bool = True

    @field_validator("customer_ids")
    @classmethod
    def ids_must_be_positive(cls, v: list[int]) -> list[int]:
        invalid = [x for x in v if x <= 0]
        if invalid:
            raise ValueError(f"All customer_ids must be > 0. Invalid: {invalid[:5]}")
        return v
