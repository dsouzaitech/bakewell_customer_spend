"""
src.api.routers.customers
==========================
GET /customers  -- paginated list of customers with recent feature snapshot
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query
from sqlalchemy import text

from src.api.dependencies import EngineDep
from src.api.models.responses import CustomerSummary, CustomersResponse
from src.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/customers", tags=["Customers"])

_CUSTOMERS_SQL = """
SELECT
    cf.customer_id,
    DATE_FORMAT(MAX(cf.feature_date), '%%Y-%%m-%%d') AS feature_date,
    AVG(cf.recency_days)        AS recency_days,
    AVG(cf.total_spend_90d)     AS total_spend_90d,
    AVG(cf.rfm_monetary_score)  AS rfm_monetary_score
FROM customer_features cf
GROUP BY cf.customer_id
ORDER BY cf.customer_id
LIMIT :limit OFFSET :offset
"""

_COUNT_SQL = "SELECT COUNT(DISTINCT customer_id) AS n FROM customer_features"


@router.get(
    "",
    response_model=CustomersResponse,
    summary="List customers",
    description=(
        "Returns a paginated list of customer IDs with a snapshot of their most "
        "recent features (recency, 90-day spend, monetary RFM score)."
    ),
)
async def list_customers(
    engine: EngineDep,
    page: Annotated[int, Query(ge=1, description="Page number (1-indexed)")] = 1,
    page_size: Annotated[int, Query(ge=1, le=500, description="Rows per page")] = 50,
) -> CustomersResponse:
    offset = (page - 1) * page_size

    with engine.connect() as conn:
        count_row = conn.execute(text(_COUNT_SQL)).fetchone()
        total = int(count_row[0]) if count_row else 0

        rows = conn.execute(
            text(_CUSTOMERS_SQL),
            {"limit": page_size, "offset": offset},
        ).mappings().all()

    customers = [
        CustomerSummary(
            customer_id=int(r["customer_id"]),
            feature_date=str(r["feature_date"]) if r["feature_date"] else None,
            recency_days=float(r["recency_days"]) if r["recency_days"] is not None else None,
            total_spend_90d=float(r["total_spend_90d"]) if r["total_spend_90d"] is not None else None,
            rfm_monetary_score=float(r["rfm_monetary_score"]) if r["rfm_monetary_score"] is not None else None,
        )
        for r in rows
    ]

    return CustomersResponse(
        customers=customers,
        total=total,
        page=page,
        page_size=page_size,
    )
