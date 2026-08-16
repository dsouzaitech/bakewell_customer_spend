"""
src.features.transformers.lifetime
====================================
Customer lifetime features — how long a customer has been active.

``tenure_days`` is computed from ``customer_created_at`` (the customer account
creation date in the customers table) to ``as_of_date``, **not** from first
transaction, to avoid survivorship bias with customers who signed up but haven't
purchased yet.

Features produced
-----------------
tenure_days             Days from customer_created_at to as_of_date.
tenure_weeks            tenure_days / 7.
tenure_months           tenure_days / 30.44.
active_days             Days from first transaction to last transaction + 1.
active_months           Distinct calendar months with at least one transaction.
lifetime_spend          Total net spend across all history.
spend_per_tenure_day    lifetime_spend / tenure_days  (LTV velocity).
lifetime_tx_count       Total transaction count across all history.
tx_per_tenure_month     lifetime_tx_count / tenure_months.
days_since_first_tx     Days from first ever transaction to as_of_date.
days_since_last_tx      Days from last transaction to as_of_date (= recency).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.features.base import BaseTransformer
from src.utils.logging import get_logger

logger = get_logger(__name__)


class CustomerLifetimeTransformer(BaseTransformer):
    """Generates customer lifetime value and age features."""

    def __init__(self) -> None:
        super().__init__(name="CustomerLifetimeTransformer")
        self._feature_names = [
            "tenure_days", "tenure_weeks", "tenure_months",
            "active_days", "active_months",
            "lifetime_spend", "spend_per_tenure_day",
            "lifetime_tx_count", "tx_per_tenure_month",
            "days_since_first_tx", "days_since_last_tx",
        ]

    def fit_transform(self, raw_df: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
        if raw_df.empty:
            logger.warning("[CustomerLifetimeTransformer] Empty input.")
            return pd.DataFrame(columns=["customer_id"] + self._feature_names)

        df = raw_df.copy()
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        df["net_amount"] = pd.to_numeric(df["net_amount"], errors="coerce").fillna(0.0)
        as_of_ts = pd.Timestamp(as_of_date)

        has_created_at = "customer_created_at" in df.columns
        if has_created_at:
            df["customer_created_at"] = pd.to_datetime(df["customer_created_at"])

        agg = (
            df.groupby("customer_id")
            .agg(
                first_tx=("transaction_date", "min"),
                last_tx=("transaction_date", "max"),
                lifetime_spend=("net_amount", "sum"),
                lifetime_tx_count=("net_amount", "count"),
                **({"created_at": ("customer_created_at", "first")} if has_created_at else {}),
            )
            .reset_index()
        )

        if has_created_at:
            agg["tenure_days"] = (as_of_ts - agg["created_at"]).dt.days.astype(float)
        else:
            # Fallback: use first transaction as account start
            agg["tenure_days"] = (as_of_ts - agg["first_tx"]).dt.days.astype(float)

        agg["tenure_days"] = agg["tenure_days"].clip(lower=1)  # minimum 1 day
        agg["tenure_weeks"] = agg["tenure_days"] / 7.0
        agg["tenure_months"] = agg["tenure_days"] / 30.44

        agg["active_days"] = (agg["last_tx"] - agg["first_tx"]).dt.days.astype(float) + 1
        agg["days_since_first_tx"] = (as_of_ts - agg["first_tx"]).dt.days.astype(float)
        agg["days_since_last_tx"] = (as_of_ts - agg["last_tx"]).dt.days.astype(float)

        # Active months: count distinct year-month combos per customer
        df["ym"] = df["transaction_date"].dt.to_period("M")
        active_months = (
            df.groupby("customer_id")["ym"]
            .nunique()
            .reset_index()
            .rename(columns={"ym": "active_months"})
        )
        agg = agg.merge(active_months, on="customer_id", how="left")

        agg["spend_per_tenure_day"] = agg["lifetime_spend"] / agg["tenure_days"]
        agg["tx_per_tenure_month"] = np.where(
            agg["tenure_months"] > 0,
            agg["lifetime_tx_count"] / agg["tenure_months"],
            0.0,
        )

        result = agg[["customer_id"] + self._feature_names].copy()
        self._log_shape(result, "output")
        return result
