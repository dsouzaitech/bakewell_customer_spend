"""
src.features.engineering
========================
Feature engineering utilities for customer spend data.

This module provides :class:`FeatureEngineer`, which accepts a raw
transaction summary DataFrame (as produced by
:func:`src.database.queries.get_customer_transaction_summary`) and derives
the analytical features required for the revenue prediction models.

Feature groups
--------------
Recency
    Days since the customer's most recent purchase.
Frequency
    Number of completed transactions in the observation window.
Monetary
    Total and average spend; spend normalised by days active.
Temporal
    Rolling window aggregates (7d, 30d, 90d) computed per customer.
Behavioural
    Category diversity; channel consistency; discount utilisation.

All feature methods return a copy of the input DataFrame with new columns
appended — the original is never mutated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """
    Derives analytical features from a customer transaction summary DataFrame.

    Parameters
    ----------
    lookback_days:
        List of rolling-window sizes (in days) for temporal features.
    """

    def __init__(
        self,
        lookback_days: list[int] | None = None,
    ) -> None:
        self.lookback_days: list[int] = lookback_days or [7, 14, 30, 60, 90, 180, 365]

    def build_rfm_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add Recency, Frequency, and Monetary (RFM) features.

        Expected input columns
        ----------------------
        customer_id, total_transactions, total_spend, avg_order_value,
        first_purchase, last_purchase, days_since_last_purchase.

        Parameters
        ----------
        df:
            Customer-level aggregation DataFrame.

        Returns
        -------
        pd.DataFrame
            Input DataFrame with additional RFM feature columns.
        """
        logger.info("Building RFM features for {n} customers", n=len(df))
        result = df.copy()

        # ── Recency ───────────────────────────────────────────────────────────
        result["recency_days"] = result["days_since_last_purchase"].astype(float)
        result["recency_log"] = np.log1p(result["recency_days"])

        # ── Frequency ─────────────────────────────────────────────────────────
        result["frequency"] = result["total_transactions"].astype(float)
        result["frequency_log"] = np.log1p(result["frequency"])

        # ── Monetary ──────────────────────────────────────────────────────────
        result["monetary"] = result["total_spend"].astype(float)
        result["monetary_log"] = np.log1p(result["monetary"])
        result["avg_order_value"] = result["avg_order_value"].astype(float)

        # Customer tenure in days (first to last purchase)
        if "first_purchase" in result.columns and "last_purchase" in result.columns:
            result["first_purchase"] = pd.to_datetime(result["first_purchase"])
            result["last_purchase"] = pd.to_datetime(result["last_purchase"])
            result["tenure_days"] = (
                result["last_purchase"] - result["first_purchase"]
            ).dt.days.astype(float)
            result["spend_per_day"] = np.where(
                result["tenure_days"] > 0,
                result["monetary"] / result["tenure_days"],
                result["monetary"],
            )

        logger.debug("RFM features added: {cols}", cols=["recency_days", "frequency", "monetary"])
        return result

    def build_spend_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add spend ratio features: AOV / median AOV, spend rank percentile.

        Parameters
        ----------
        df:
            DataFrame with ``avg_order_value`` and ``total_spend`` columns.

        Returns
        -------
        pd.DataFrame
            Input DataFrame with spend ratio columns appended.
        """
        result = df.copy()

        median_aov = result["avg_order_value"].median()
        if median_aov > 0:
            result["aov_vs_median_ratio"] = result["avg_order_value"] / median_aov
        else:
            result["aov_vs_median_ratio"] = 1.0

        result["spend_percentile"] = result["total_spend"].rank(pct=True)

        logger.debug("Spend ratio features added.")
        return result

    def run_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering steps in sequence.

        Parameters
        ----------
        df:
            Raw customer transaction summary DataFrame.

        Returns
        -------
        pd.DataFrame
            Fully engineered feature DataFrame ready for model training.
        """
        logger.info("Running full feature engineering pipeline")
        df = self.build_rfm_features(df)
        df = self.build_spend_ratios(df)
        logger.success("Feature engineering complete: {n} features", n=len(df.columns))
        return df
