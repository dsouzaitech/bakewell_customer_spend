"""
src.features.transformers.rolling
==================================
Rolling-window spend aggregation transformer.

Computes 30-day, 90-day and 365-day spend / order windows relative to
``as_of_date``.  All windows look **backwards** from that date, so no future
data can contaminate features.

Features produced
-----------------
total_spend_30d             Net spend in the last 30 days.
total_spend_90d             Net spend in the last 90 days.
total_spend_365d            Net spend in the last 365 days.
tx_count_30d                Transaction count in last 30 days.
tx_count_90d                Transaction count in last 90 days.
tx_count_365d               Transaction count in last 365 days.
avg_order_value_30d         Mean net amount per order, 30-day window.
avg_order_value_90d         Mean net amount per order, 90-day window.
avg_order_value_365d        Mean net amount per order, 365-day window.
spend_per_day_30d           total_spend_30d / 30.
spend_per_day_90d           total_spend_90d / 90.
spend_per_day_365d          total_spend_365d / 365.
unique_products_30d         Distinct product_id values in 30-day window.
unique_products_90d         Distinct product_id values in 90-day window.
unique_categories_30d       Distinct category values in 30-day window.
unique_categories_90d       Distinct category values in 90-day window.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.features.base import BaseTransformer
from src.utils.logging import get_logger

logger = get_logger(__name__)

_WINDOWS: dict[str, int] = {"30d": 30, "90d": 90, "365d": 365}


class RollingSpendTransformer(BaseTransformer):
    """Aggregates spend over 30 / 90 / 365-day windows per customer."""

    def __init__(self) -> None:
        super().__init__(name="RollingSpendTransformer")
        self._feature_names = [
            "total_spend_30d", "total_spend_90d", "total_spend_365d",
            "tx_count_30d", "tx_count_90d", "tx_count_365d",
            "avg_order_value_30d", "avg_order_value_90d", "avg_order_value_365d",
            "spend_per_day_30d", "spend_per_day_90d", "spend_per_day_365d",
            "unique_products_30d", "unique_products_90d",
            "unique_categories_30d", "unique_categories_90d",
        ]

    def fit_transform(self, raw_df: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
        if raw_df.empty:
            logger.warning("[RollingSpendTransformer] Empty input.")
            return pd.DataFrame(columns=["customer_id"] + self._feature_names)

        df = raw_df.copy()
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        df["net_amount"] = pd.to_numeric(df["net_amount"], errors="coerce").fillna(0.0)
        as_of_ts = pd.Timestamp(as_of_date)

        customer_ids = df["customer_id"].unique()
        records: list[dict] = []

        for window_name, days in _WINDOWS.items():
            cutoff = as_of_ts - timedelta(days=days)
            mask = df["transaction_date"] >= cutoff  # & < as_of_date already applied
            wdf = df[mask]

            agg = wdf.groupby("customer_id").agg(
                **{
                    f"total_spend_{window_name}": ("net_amount", "sum"),
                    f"tx_count_{window_name}": ("net_amount", "count"),
                }
            )

            if "product_id" in df.columns:
                prod_agg = wdf.groupby("customer_id")["product_id"].nunique().rename(
                    f"unique_products_{window_name}"
                )
                agg = agg.join(prod_agg, how="left")
            else:
                agg[f"unique_products_{window_name}"] = np.nan

            if "category" in df.columns:
                cat_agg = wdf.groupby("customer_id")["category"].nunique().rename(
                    f"unique_categories_{window_name}"
                )
                agg = agg.join(cat_agg, how="left")
            else:
                agg[f"unique_categories_{window_name}"] = np.nan

            records.append(agg)

        # Combine all windows
        result = pd.DataFrame(index=pd.Index(customer_ids, name="customer_id"))
        for agg in records:
            result = result.join(agg, how="left")

        result = result.fillna(0).reset_index().rename(columns={"index": "customer_id"})
        if "customer_id" not in result.columns:
            result = result.reset_index()

        # Derived features
        for days, window_name in [(30, "30d"), (90, "90d"), (365, "365d")]:
            spend_col = f"total_spend_{window_name}"
            count_col = f"tx_count_{window_name}"
            result[f"avg_order_value_{window_name}"] = np.where(
                result[count_col] > 0,
                result[spend_col] / result[count_col],
                0.0,
            )
            result[f"spend_per_day_{window_name}"] = result[spend_col] / days

        result = result[["customer_id"] + self._feature_names].copy()
        self._log_shape(result, "output")
        return result
