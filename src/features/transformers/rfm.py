"""
src.features.transformers.rfm
=============================
Recency, Frequency, Monetary (RFM) feature transformer.

All features are computed strictly from data before ``as_of_date``.

Features produced
-----------------
recency_days            Days since last completed transaction.
recency_log             log1p(recency_days)  — reduces right-skew.
frequency_total         Total completed transaction count.
frequency_log           log1p(frequency_total).
monetary_total          Sum of (amount - discount_amount).
monetary_log            log1p(monetary_total).
monetary_mean           Average net amount per transaction (AOV).
monetary_median         Median net amount.
monetary_std            Std-dev of net amounts.
discount_total          Sum of discount_amount across all transactions.
discount_rate           discount_total / gross_total  (0-1).
rfm_r_score             Recency quartile score 1-4 (4 = most recent).
rfm_f_score             Frequency quartile score 1-4 (4 = most frequent).
rfm_m_score             Monetary quartile score 1-4 (4 = highest spend).
rfm_combined_score      rfm_r_score + rfm_f_score + rfm_m_score (3-12).

Data leakage prevention
-----------------------
* Only rows where ``transaction_date < as_of_date`` are used.
* Population percentile breakpoints are computed from the same filtered
  cohort, not from a statically fitted state.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.features.base import BaseTransformer
from src.utils.logging import get_logger

logger = get_logger(__name__)


class RFMTransformer(BaseTransformer):
    """Computes Recency, Frequency and Monetary features per customer."""

    def __init__(self) -> None:
        super().__init__(name="RFMTransformer")
        self._feature_names = [
            "recency_days", "recency_log",
            "frequency_total", "frequency_log",
            "monetary_total", "monetary_log", "monetary_mean",
            "monetary_median", "monetary_std",
            "discount_total", "discount_rate",
            "rfm_r_score", "rfm_f_score", "rfm_m_score", "rfm_combined_score",
        ]

    def fit_transform(self, raw_df: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
        """
        Compute RFM features for every customer in ``raw_df``.

        Parameters
        ----------
        raw_df:
            Pre-filtered transaction DataFrame (transaction_date < as_of_date).
            Must contain: customer_id, transaction_date, net_amount,
            discount_amount, amount.
        as_of_date:
            Observation date used for recency calculation.

        Returns
        -------
        pd.DataFrame
            customer_id-indexed RFM feature DataFrame.
        """
        if raw_df.empty:
            logger.warning("[RFMTransformer] Empty input — returning empty DataFrame.")
            return pd.DataFrame(columns=["customer_id"] + self._feature_names)

        as_of_ts = pd.Timestamp(as_of_date)
        df = raw_df.copy()
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        df["net_amount"] = pd.to_numeric(df["net_amount"], errors="coerce").fillna(0.0)
        df["discount_amount"] = pd.to_numeric(df["discount_amount"], errors="coerce").fillna(0.0)
        df["amount"] = pd.to_numeric(df.get("amount", df["net_amount"]), errors="coerce").fillna(0.0)

        agg = (
            df.groupby("customer_id")
            .agg(
                last_purchase=("transaction_date", "max"),
                frequency_total=("net_amount", "count"),
                monetary_total=("net_amount", "sum"),
                monetary_mean=("net_amount", "mean"),
                monetary_median=("net_amount", "median"),
                monetary_std=("net_amount", "std"),
                discount_total=("discount_amount", "sum"),
                gross_total=("amount", "sum"),
            )
            .reset_index()
        )

        agg["recency_days"] = (as_of_ts - agg["last_purchase"]).dt.days.astype(float)
        agg["recency_log"] = np.log1p(agg["recency_days"])
        agg["frequency_log"] = np.log1p(agg["frequency_total"])
        agg["monetary_log"] = np.log1p(agg["monetary_total"])
        agg["monetary_std"] = agg["monetary_std"].fillna(0.0)
        agg["discount_rate"] = np.where(
            agg["gross_total"] > 0,
            agg["discount_total"] / agg["gross_total"],
            0.0,
        )

        # ── Quartile RFM scores (computed on current cohort only) ─────────────
        def _safe_qcut(series: pd.Series, labels: list) -> pd.Series:
            try:
                return pd.qcut(series, q=4, labels=labels, duplicates="drop").astype(float)
            except ValueError:
                return pd.Series(2.0, index=series.index)  # fallback mid-score

        # Recency: lower days = better = higher score (reverse)
        agg["rfm_r_score"] = _safe_qcut(agg["recency_days"], labels=[4, 3, 2, 1])
        agg["rfm_f_score"] = _safe_qcut(
            agg["frequency_total"].rank(method="first"), labels=[1, 2, 3, 4]
        )
        agg["rfm_m_score"] = _safe_qcut(
            agg["monetary_total"].rank(method="first"), labels=[1, 2, 3, 4]
        )
        agg["rfm_combined_score"] = (
            agg["rfm_r_score"] + agg["rfm_f_score"] + agg["rfm_m_score"]
        )

        result = agg[["customer_id"] + self._feature_names].copy()
        self._log_shape(result, "output")
        logger.info(
            "[RFMTransformer] Computed {f} features for {n} customers as of {d}",
            f=len(self._feature_names), n=len(result), d=as_of_date,
        )
        return result
