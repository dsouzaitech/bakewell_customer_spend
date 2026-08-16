"""
src.dashboard.data.business
============================
MySQL data-fetching layer for the Business Analytics Dashboard.

All public functions return a ``pd.DataFrame``.  Every query is wrapped in a
try/except so a missing table or column returns an **empty DataFrame** with the
expected columns rather than crashing the dashboard.

Tables read (SELECT only — no DML):
    orders              customer transactions (amount, date, category, region)
    customers           customer master (segment, region, created_at)
    customer_features   engineered features (RFM scores, spend, recency)
    monthly_predictions ML predictions per customer per month
    training_metrics    model training run results
    model_evaluations   evaluation metrics per model
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy import Engine, text

from src.utils.logging import get_logger

logger = get_logger(__name__)


def _safe_query(engine: Engine, sql: str, params: dict | None = None) -> pd.DataFrame:
    """Execute a query and return a DataFrame; return empty on any error."""
    try:
        with engine.connect() as conn:
            return pd.read_sql(text(sql), conn, params=params or {})
    except Exception as exc:
        logger.warning("[Dashboard.data] Query failed ({e}). Returning empty DataFrame.", e=exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Monthly Revenue
# ---------------------------------------------------------------------------

_MONTHLY_REVENUE_SQL = """
SELECT
    DATE_FORMAT(o.order_date, '%%Y-%%m')      AS year_month,
    YEAR(o.order_date)                         AS year,
    MONTH(o.order_date)                        AS month,
    COUNT(DISTINCT o.order_id)                 AS order_count,
    COUNT(DISTINCT o.customer_id)              AS unique_customers,
    SUM(o.total_amount)                        AS total_revenue,
    AVG(o.total_amount)                        AS avg_order_value
FROM orders o
WHERE o.order_date >= DATE_SUB(CURDATE(), INTERVAL 24 MONTH)
GROUP BY YEAR(o.order_date), MONTH(o.order_date)
ORDER BY year, month
"""


def get_monthly_revenue(engine: Engine) -> pd.DataFrame:
    """Monthly revenue, order count, AOV — last 24 months."""
    return _safe_query(engine, _MONTHLY_REVENUE_SQL)


# ---------------------------------------------------------------------------
# Customer Spend
# ---------------------------------------------------------------------------

_CUSTOMER_SPEND_SQL = """
SELECT
    cf.customer_id,
    cf.recency_days,
    cf.total_spend_30d,
    cf.total_spend_90d,
    cf.total_spend_365d,
    cf.frequency_365d,
    cf.avg_order_value_90d,
    cf.rfm_recency_score,
    cf.rfm_frequency_score,
    cf.rfm_monetary_score,
    cf.spend_percentile,
    cf.tenure_days
FROM customer_features cf
ORDER BY cf.total_spend_365d DESC
"""


def get_customer_spend(engine: Engine) -> pd.DataFrame:
    """Customer-level spend features from customer_features."""
    return _safe_query(engine, _CUSTOMER_SPEND_SQL)


# ---------------------------------------------------------------------------
# Top Customers
# ---------------------------------------------------------------------------

_TOP_CUSTOMERS_SQL = """
SELECT
    cf.customer_id,
    COALESCE(c.name, CONCAT('Customer ', cf.customer_id)) AS customer_name,
    cf.total_spend_365d,
    cf.total_spend_90d,
    cf.frequency_365d,
    cf.avg_order_value_90d,
    cf.rfm_monetary_score,
    cf.spend_percentile
FROM customer_features cf
LEFT JOIN customers c ON c.id = cf.customer_id
ORDER BY cf.total_spend_365d DESC
LIMIT 50
"""


def get_top_customers(engine: Engine, n: int = 20) -> pd.DataFrame:
    df = _safe_query(engine, _TOP_CUSTOMERS_SQL)
    return df.head(n) if not df.empty else df


# ---------------------------------------------------------------------------
# Customer Segmentation (RFM)
# ---------------------------------------------------------------------------

_SEGMENTATION_SQL = """
SELECT
    cf.customer_id,
    cf.rfm_recency_score,
    cf.rfm_frequency_score,
    cf.rfm_monetary_score,
    cf.total_spend_365d,
    cf.recency_days,
    cf.frequency_365d,
    cf.tenure_days,
    cf.spend_percentile,
    CASE
        WHEN cf.rfm_recency_score >= 4 AND cf.rfm_monetary_score >= 4  THEN 'Champions'
        WHEN cf.rfm_recency_score >= 3 AND cf.rfm_frequency_score >= 3 THEN 'Loyal Customers'
        WHEN cf.rfm_recency_score >= 4 AND cf.rfm_monetary_score < 3   THEN 'Recent Customers'
        WHEN cf.rfm_recency_score <= 2 AND cf.rfm_monetary_score >= 4  THEN 'At Risk'
        WHEN cf.rfm_recency_score <= 2 AND cf.rfm_monetary_score <= 2  THEN 'Lost Customers'
        ELSE 'Potential Loyalists'
    END AS segment
FROM customer_features cf
"""


def get_customer_segmentation(engine: Engine) -> pd.DataFrame:
    """Customer RFM segments."""
    return _safe_query(engine, _SEGMENTATION_SQL)


# ---------------------------------------------------------------------------
# Regional Analysis
# ---------------------------------------------------------------------------

_REGIONAL_SQL = """
SELECT
    COALESCE(o.region, 'Unknown') AS region,
    COUNT(DISTINCT o.customer_id) AS unique_customers,
    COUNT(DISTINCT o.order_id)    AS order_count,
    SUM(o.total_amount)           AS total_revenue,
    AVG(o.total_amount)           AS avg_order_value
FROM orders o
WHERE o.order_date >= DATE_SUB(CURDATE(), INTERVAL 12 MONTH)
GROUP BY o.region
ORDER BY total_revenue DESC
"""


def get_regional_analysis(engine: Engine) -> pd.DataFrame:
    """Revenue and orders by region — last 12 months."""
    return _safe_query(engine, _REGIONAL_SQL)


# ---------------------------------------------------------------------------
# Product Categories
# ---------------------------------------------------------------------------

_CATEGORIES_SQL = """
SELECT
    COALESCE(o.category, 'Uncategorised') AS category,
    COUNT(DISTINCT o.order_id)             AS order_count,
    COUNT(DISTINCT o.customer_id)          AS unique_customers,
    SUM(o.total_amount)                    AS total_revenue,
    AVG(o.total_amount)                    AS avg_order_value,
    SUM(o.total_amount) /
        SUM(SUM(o.total_amount)) OVER ()   AS revenue_share
FROM orders o
WHERE o.order_date >= DATE_SUB(CURDATE(), INTERVAL 12 MONTH)
GROUP BY o.category
ORDER BY total_revenue DESC
"""

_CATEGORY_TREND_SQL = """
SELECT
    DATE_FORMAT(o.order_date, '%%Y-%%m') AS year_month,
    COALESCE(o.category, 'Uncategorised') AS category,
    SUM(o.total_amount)                   AS revenue
FROM orders o
WHERE o.order_date >= DATE_SUB(CURDATE(), INTERVAL 12 MONTH)
GROUP BY year_month, o.category
ORDER BY year_month, o.category
"""


def get_product_categories(engine: Engine) -> pd.DataFrame:
    """Revenue by product category."""
    return _safe_query(engine, _CATEGORIES_SQL)


def get_category_trend(engine: Engine) -> pd.DataFrame:
    """Monthly revenue per category."""
    return _safe_query(engine, _CATEGORY_TREND_SQL)


# ---------------------------------------------------------------------------
# Spend Distribution
# ---------------------------------------------------------------------------

_SPEND_DISTRIBUTION_SQL = """
SELECT
    cf.total_spend_365d AS annual_spend,
    cf.total_spend_90d  AS quarterly_spend,
    cf.avg_order_value_90d,
    cf.spend_percentile
FROM customer_features cf
WHERE cf.total_spend_365d > 0
"""


def get_spend_distribution(engine: Engine) -> pd.DataFrame:
    """Raw spend values for distribution / histogram charts."""
    return _safe_query(engine, _SPEND_DISTRIBUTION_SQL)


# ---------------------------------------------------------------------------
# Forecast Trends
# ---------------------------------------------------------------------------

_FORECAST_SQL = """
SELECT
    mp.prediction_year,
    mp.prediction_month,
    CONCAT(mp.prediction_year, '-', LPAD(mp.prediction_month, 2, '0')) AS year_month,
    COUNT(DISTINCT mp.customer_id) AS n_customers,
    SUM(mp.predicted_spend)        AS total_predicted_spend,
    AVG(mp.predicted_spend)        AS avg_predicted_spend,
    MAX(mp.predicted_spend)        AS max_predicted_spend,
    MIN(mp.predicted_spend)        AS min_predicted_spend
FROM monthly_predictions mp
GROUP BY mp.prediction_year, mp.prediction_month
ORDER BY mp.prediction_year, mp.prediction_month
"""

_FORECAST_VS_ACTUAL_SQL = """
SELECT
    DATE_FORMAT(o.order_date, '%%Y-%%m') AS year_month,
    SUM(o.total_amount)                  AS actual_revenue,
    NULL                                 AS predicted_revenue
FROM orders o
WHERE o.order_date >= DATE_SUB(CURDATE(), INTERVAL 12 MONTH)
GROUP BY year_month
ORDER BY year_month
"""


def get_forecast_trends(engine: Engine) -> pd.DataFrame:
    """Aggregated monthly predictions."""
    return _safe_query(engine, _FORECAST_SQL)


def get_actual_revenue_monthly(engine: Engine) -> pd.DataFrame:
    """Actual monthly revenue for vs-prediction chart."""
    return _safe_query(engine, _FORECAST_VS_ACTUAL_SQL)


# ---------------------------------------------------------------------------
# Feature Importance (from customer_features column stats)
# ---------------------------------------------------------------------------

_FEATURE_STATS_SQL = """
SELECT
    AVG(ABS(cf.recency_days))              AS recency_days,
    AVG(ABS(cf.frequency_365d))            AS frequency_365d,
    AVG(ABS(cf.total_spend_365d))          AS total_spend_365d,
    AVG(ABS(cf.avg_order_value_90d))       AS avg_order_value_90d,
    AVG(ABS(cf.unique_categories_90d))     AS unique_categories_90d,
    AVG(ABS(cf.discount_utilisation_rate)) AS discount_utilisation_rate,
    AVG(ABS(cf.tenure_days))               AS tenure_days,
    AVG(ABS(cf.spend_percentile))          AS spend_percentile
FROM customer_features cf
"""

_MODEL_EVAL_SQL = """
SELECT
    me.model_name,
    me.algorithm,
    me.split,
    me.rmse,
    me.mae,
    me.mape,
    me.r2,
    me.n_samples,
    me.created_at
FROM model_evaluations me
ORDER BY me.created_at DESC
LIMIT 200
"""

_TRAINING_METRICS_SQL = """
SELECT
    tm.run_id,
    tm.model_name,
    tm.algorithm,
    tm.rmse_test,
    tm.mae_test,
    tm.r2_test,
    tm.n_features,
    tm.training_samples,
    tm.created_at
FROM training_metrics tm
ORDER BY tm.created_at DESC
LIMIT 100
"""


def get_feature_column_stats(engine: Engine) -> pd.DataFrame:
    """Average absolute feature values (proxy importance when SHAP unavailable)."""
    return _safe_query(engine, _FEATURE_STATS_SQL)


def get_model_evaluations(engine: Engine) -> pd.DataFrame:
    """All model evaluation rows from model_evaluations."""
    return _safe_query(engine, _MODEL_EVAL_SQL)


def get_training_metrics(engine: Engine) -> pd.DataFrame:
    """Training run metrics from training_metrics."""
    return _safe_query(engine, _TRAINING_METRICS_SQL)
