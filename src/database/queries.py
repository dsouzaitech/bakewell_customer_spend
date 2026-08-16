"""
src.database.queries
====================
Pre-built, parameterised analytical SQL queries for the platform.

These functions return raw SQLAlchemy :class:`~sqlalchemy.engine.Result`
objects or Pandas DataFrames, depending on the use-case.  They are intended
for read-heavy analytical workloads (dashboards, feature engineering) rather
than transactional mutations, which belong in :mod:`src.database.repository`.

All queries are typed, documented, and tested so that SQL logic is
concentrated here rather than scattered across pipeline code.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Customer queries
# ──────────────────────────────────────────────────────────────────────────────


def get_customer_transaction_summary(
    db: Session,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    """
    Aggregate per-customer transaction statistics within a date window.

    Returns a DataFrame with columns:
        customer_id, total_transactions, total_spend, avg_order_value,
        first_purchase, last_purchase, days_since_last_purchase.

    Parameters
    ----------
    db:
        Active SQLAlchemy session.
    start_date:
        Inclusive lower bound on ``transaction_date``.  No filter if ``None``.
    end_date:
        Inclusive upper bound on ``transaction_date``.  No filter if ``None``.
    """
    where_clauses: list[str] = ["t.status = 'completed'"]
    params: dict[str, str] = {}

    if start_date:
        where_clauses.append("DATE(t.transaction_date) >= :start_date")
        params["start_date"] = str(start_date)
    if end_date:
        where_clauses.append("DATE(t.transaction_date) <= :end_date")
        params["end_date"] = str(end_date)

    where_sql = " AND ".join(where_clauses)

    sql = text(f"""
        SELECT
            c.id                                       AS customer_id,
            COUNT(t.id)                                AS total_transactions,
            SUM(t.amount - t.discount_amount)          AS total_spend,
            AVG(t.amount - t.discount_amount)          AS avg_order_value,
            MIN(DATE(t.transaction_date))              AS first_purchase,
            MAX(DATE(t.transaction_date))              AS last_purchase,
            DATEDIFF(CURDATE(), MAX(t.transaction_date)) AS days_since_last_purchase
        FROM customers c
        INNER JOIN transactions t ON t.customer_id = c.id
        WHERE {where_sql}
        GROUP BY c.id
        ORDER BY total_spend DESC
    """)

    logger.debug("Running customer transaction summary query")
    result = db.execute(sql, params)
    return pd.DataFrame(result.mappings().all())


def get_revenue_by_category(
    db: Session,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    """
    Aggregate completed transaction revenue grouped by product category.

    Returns a DataFrame with columns:
        category_id, category_name, total_transactions, total_revenue,
        avg_order_value, unique_customers.
    """
    where_clauses: list[str] = ["t.status = 'completed'"]
    params: dict[str, str] = {}

    if start_date:
        where_clauses.append("DATE(t.transaction_date) >= :start_date")
        params["start_date"] = str(start_date)
    if end_date:
        where_clauses.append("DATE(t.transaction_date) <= :end_date")
        params["end_date"] = str(end_date)

    where_sql = " AND ".join(where_clauses)

    sql = text(f"""
        SELECT
            pc.id                                      AS category_id,
            pc.name                                    AS category_name,
            COUNT(t.id)                                AS total_transactions,
            SUM(t.amount - t.discount_amount)          AS total_revenue,
            AVG(t.amount - t.discount_amount)          AS avg_order_value,
            COUNT(DISTINCT t.customer_id)              AS unique_customers
        FROM product_categories pc
        INNER JOIN transactions t ON t.category_id = pc.id
        WHERE {where_sql}
        GROUP BY pc.id, pc.name
        ORDER BY total_revenue DESC
    """)

    logger.debug("Running revenue by category query")
    result = db.execute(sql, params)
    return pd.DataFrame(result.mappings().all())


def get_monthly_revenue_trend(
    db: Session,
    months: int = 12,
) -> pd.DataFrame:
    """
    Return month-by-month revenue and transaction counts for the past N months.

    Parameters
    ----------
    db:
        Active SQLAlchemy session.
    months:
        Number of calendar months to look back from today.
    """
    sql = text("""
        SELECT
            DATE_FORMAT(t.transaction_date, '%Y-%m')   AS month,
            COUNT(t.id)                                AS total_transactions,
            COUNT(DISTINCT t.customer_id)              AS unique_customers,
            SUM(t.amount - t.discount_amount)          AS total_revenue,
            AVG(t.amount - t.discount_amount)          AS avg_order_value
        FROM transactions t
        WHERE
            t.status = 'completed'
            AND t.transaction_date >= DATE_SUB(CURDATE(), INTERVAL :months MONTH)
        GROUP BY DATE_FORMAT(t.transaction_date, '%Y-%m')
        ORDER BY month ASC
    """)

    logger.debug("Running monthly revenue trend query: months={m}", m=months)
    result = db.execute(sql, {"months": months})
    return pd.DataFrame(result.mappings().all())
