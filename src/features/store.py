"""
src.features.store
===================
Feature persistence layer — MySQL upsert and Parquet writer.

``FeatureStore`` accepts a :class:`~src.features.base.FeatureMatrix` and:

* Upserts the ``customer_features`` MySQL table using
  ``INSERT … ON DUPLICATE KEY UPDATE`` so re-running the pipeline for the
  same ``as_of_date`` is idempotent.
* Saves the full wide feature matrix to a Parquet file at
  ``data/processed/customer_features_YYYYMMDD.parquet``.

MySQL column mapping
--------------------
The ``customer_features`` table has a fixed schema defined in
``database/schema.sql``.  Only the columns that exist in both the feature
matrix AND the table schema are written; extra engineered columns go to
Parquet only (full fidelity, no schema constraint).

Table columns handled
---------------------
customer_id, recency_days, frequency_30d, frequency_90d, frequency_365d,
total_spend_30d, total_spend_90d, total_spend_365d,
avg_order_value_90d, spend_per_day_365d, unique_categories_90d,
discount_utilisation_rate, tenure_days, aov_vs_median_ratio,
spend_percentile, rfm_recency_score, rfm_frequency_score, rfm_monetary_score,
as_of_date.
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from src.features.base import FeatureMatrix
from src.utils.logging import get_logger

logger = get_logger(__name__)

# ── MySQL table column → feature matrix column mapping ────────────────────────
_MYSQL_COLUMN_MAP: dict[str, str] = {
    "recency_days": "recency_days",
    "frequency_30d": "tx_count_30d",
    "frequency_90d": "tx_count_90d",
    "frequency_365d": "tx_count_365d",
    "total_spend_30d": "total_spend_30d",
    "total_spend_90d": "total_spend_90d",
    "total_spend_365d": "total_spend_365d",
    "avg_order_value_90d": "avg_order_value_90d",
    "spend_per_day_365d": "spend_per_day_365d",
    "unique_categories_90d": "unique_categories_90d",
    "discount_utilisation_rate": "discount_utilisation_rate",
    "tenure_days": "tenure_days",
    "rfm_recency_score": "rfm_r_score",
    "rfm_frequency_score": "rfm_f_score",
    "rfm_monetary_score": "rfm_m_score",
}

# Derived columns computed in-store before upsert
_DERIVED_COLUMNS = ["aov_vs_median_ratio", "spend_percentile"]

_UPSERT_SQL = """
INSERT INTO customer_features (
    customer_id,
    recency_days,
    frequency_30d,
    frequency_90d,
    frequency_365d,
    total_spend_30d,
    total_spend_90d,
    total_spend_365d,
    avg_order_value_90d,
    spend_per_day_365d,
    unique_categories_90d,
    discount_utilisation_rate,
    tenure_days,
    aov_vs_median_ratio,
    spend_percentile,
    rfm_recency_score,
    rfm_frequency_score,
    rfm_monetary_score,
    as_of_date
) VALUES (
    :customer_id,
    :recency_days,
    :frequency_30d,
    :frequency_90d,
    :frequency_365d,
    :total_spend_30d,
    :total_spend_90d,
    :total_spend_365d,
    :avg_order_value_90d,
    :spend_per_day_365d,
    :unique_categories_90d,
    :discount_utilisation_rate,
    :tenure_days,
    :aov_vs_median_ratio,
    :spend_percentile,
    :rfm_recency_score,
    :rfm_frequency_score,
    :rfm_monetary_score,
    :as_of_date
)
ON DUPLICATE KEY UPDATE
    recency_days            = VALUES(recency_days),
    frequency_30d           = VALUES(frequency_30d),
    frequency_90d           = VALUES(frequency_90d),
    frequency_365d          = VALUES(frequency_365d),
    total_spend_30d         = VALUES(total_spend_30d),
    total_spend_90d         = VALUES(total_spend_90d),
    total_spend_365d        = VALUES(total_spend_365d),
    avg_order_value_90d     = VALUES(avg_order_value_90d),
    spend_per_day_365d      = VALUES(spend_per_day_365d),
    unique_categories_90d   = VALUES(unique_categories_90d),
    discount_utilisation_rate = VALUES(discount_utilisation_rate),
    tenure_days             = VALUES(tenure_days),
    aov_vs_median_ratio     = VALUES(aov_vs_median_ratio),
    spend_percentile        = VALUES(spend_percentile),
    rfm_recency_score       = VALUES(rfm_recency_score),
    rfm_frequency_score     = VALUES(rfm_frequency_score),
    rfm_monetary_score      = VALUES(rfm_monetary_score),
    as_of_date              = VALUES(as_of_date),
    updated_at              = CURRENT_TIMESTAMP
"""


class FeatureStore:
    """
    Persists :class:`~src.features.base.FeatureMatrix` to MySQL and Parquet.

    Parameters
    ----------
    engine:
        SQLAlchemy engine for the Bakewell MySQL database.
    parquet_dir:
        Root directory for Parquet output.  Defaults to ``"data/processed"``.
    batch_size:
        Rows per MySQL upsert batch.  Default 500.
    """

    def __init__(
        self,
        engine: Engine,
        parquet_dir: str | Path = "data/processed",
        batch_size: int = 500,
    ) -> None:
        self.engine = engine
        self.parquet_dir = Path(parquet_dir)
        self.batch_size = batch_size

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def save(self, matrix: FeatureMatrix) -> dict[str, Any]:
        """
        Persist the feature matrix to MySQL and Parquet.

        Parameters
        ----------
        matrix:
            The output of :class:`~src.features.pipeline.FeatureEngineeringPipeline`.

        Returns
        -------
        dict with keys: ``rows_upserted``, ``parquet_path``.
        """
        if matrix.df.empty:
            logger.warning("[FeatureStore] Empty FeatureMatrix — nothing to save.")
            return {"rows_upserted": 0, "parquet_path": None}

        mysql_df = self._prepare_mysql_df(matrix)
        rows_upserted = self._upsert_mysql(mysql_df, matrix.as_of_date)
        parquet_path = self._write_parquet(matrix)

        logger.info(
            "[FeatureStore] Saved {r} rows to MySQL, Parquet at {p}",
            r=rows_upserted, p=parquet_path,
        )
        return {"rows_upserted": rows_upserted, "parquet_path": str(parquet_path)}

    # ──────────────────────────────────────────────────────────────────────────
    # MySQL helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _prepare_mysql_df(self, matrix: FeatureMatrix) -> pd.DataFrame:
        """Build a DataFrame with exactly the columns needed for the upsert."""
        df = matrix.df.copy()

        # Rename feature matrix columns → MySQL column names
        rename_map = {fm_col: mysql_col for mysql_col, fm_col in _MYSQL_COLUMN_MAP.items()
                      if fm_col in df.columns}
        df = df.rename(columns=rename_map)

        # Compute derived columns
        if "avg_order_value_90d" in df.columns:
            median_aov = df["avg_order_value_90d"].replace(0, float("nan")).median()
            df["aov_vs_median_ratio"] = df["avg_order_value_90d"].apply(
                lambda x: x / median_aov if (median_aov and not math.isnan(median_aov)) else None
            )
        else:
            df["aov_vs_median_ratio"] = None

        if "total_spend_365d" in df.columns:
            df["spend_percentile"] = df["total_spend_365d"].rank(pct=True).round(4)
        else:
            df["spend_percentile"] = None

        # Ensure all required MySQL columns exist
        required = list(_MYSQL_COLUMN_MAP.keys()) + _DERIVED_COLUMNS
        for col in required:
            if col not in df.columns:
                df[col] = None

        mysql_cols = ["customer_id"] + required
        return df[[c for c in mysql_cols if c in df.columns]].copy()

    def _upsert_mysql(self, df: pd.DataFrame, as_of_date: date) -> int:
        """Batch-upsert rows into customer_features."""
        df["as_of_date"] = as_of_date.isoformat()
        records = df.where(pd.notnull(df), None).to_dict("records")
        total = len(records)
        n_batches = math.ceil(total / self.batch_size)
        rows_upserted = 0

        with self.engine.begin() as conn:
            for i in range(n_batches):
                batch = records[i * self.batch_size: (i + 1) * self.batch_size]
                conn.execute(text(_UPSERT_SQL), batch)
                rows_upserted += len(batch)
                logger.debug(
                    "[FeatureStore] Upserted batch {i}/{n} ({r} rows)",
                    i=i + 1, n=n_batches, r=len(batch),
                )

        logger.info("[FeatureStore] MySQL upsert complete: {r}/{t} rows.", r=rows_upserted, t=total)
        return rows_upserted

    # ──────────────────────────────────────────────────────────────────────────
    # Parquet helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _write_parquet(self, matrix: FeatureMatrix) -> Path:
        """Write the full wide feature matrix to a dated Parquet file."""
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        date_str = matrix.as_of_date.strftime("%Y%m%d")
        path = self.parquet_dir / f"customer_features_{date_str}.parquet"

        matrix.df.to_parquet(path, index=False, engine="pyarrow", compression="snappy")
        size_kb = path.stat().st_size / 1024
        logger.info(
            "[FeatureStore] Parquet written: {p} ({s:.1f} KB, {n} cols)",
            p=path, s=size_kb, n=len(matrix.df.columns),
        )
        return path
