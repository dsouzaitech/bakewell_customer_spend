"""
src.features.transformers.intervals
=====================================
Purchase-interval (inter-transaction time) features per customer.

These features characterise **how regularly** a customer buys, which is
a strong predictor of churn risk and next-purchase probability.

Features produced
-----------------
avg_days_between_tx         Mean days between consecutive transactions.
median_days_between_tx      Median days between consecutive transactions.
std_days_between_tx         Std deviation (0 for single-purchase customers).
min_days_between_tx         Minimum inter-transaction gap (burst buying).
max_days_between_tx         Maximum inter-transaction gap (longest dormancy).
cv_days_between_tx          Coefficient of variation (std / mean) of intervals.
days_since_expected_tx      as_of_date - (last_tx + avg_days_between_tx).
                            Positive ⟹ customer is overdue.
purchase_regularity_score   1 / (1 + cv_days_between_tx).  High ⟹ regular.
has_repeat_purchases        1 if customer has ≥ 2 transactions, else 0.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.features.base import BaseTransformer
from src.utils.logging import get_logger

logger = get_logger(__name__)


class PurchaseIntervalTransformer(BaseTransformer):
    """Computes inter-transaction gap statistics per customer."""

    def __init__(self) -> None:
        super().__init__(name="PurchaseIntervalTransformer")
        self._feature_names = [
            "avg_days_between_tx",
            "median_days_between_tx",
            "std_days_between_tx",
            "min_days_between_tx",
            "max_days_between_tx",
            "cv_days_between_tx",
            "days_since_expected_tx",
            "purchase_regularity_score",
            "has_repeat_purchases",
        ]

    def fit_transform(self, raw_df: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
        if raw_df.empty:
            logger.warning("[PurchaseIntervalTransformer] Empty input.")
            return pd.DataFrame(columns=["customer_id"] + self._feature_names)

        df = raw_df.copy()
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        as_of_ts = pd.Timestamp(as_of_date)

        # Deduplicate: if multiple transactions on the same day, treat as one event
        events = (
            df.groupby(["customer_id", df["transaction_date"].dt.date])
            .size()
            .reset_index()[["customer_id", "transaction_date"]]
        )
        events["transaction_date"] = pd.to_datetime(events["transaction_date"])
        events = events.sort_values(["customer_id", "transaction_date"])

        rows: list[dict] = []
        for cid, group in events.groupby("customer_id"):
            dates = group["transaction_date"].sort_values().values
            last_tx = pd.Timestamp(dates[-1])
            has_repeat = int(len(dates) >= 2)

            if len(dates) >= 2:
                gaps = np.diff(dates).astype("timedelta64[D]").astype(float)
                avg_gap = float(np.mean(gaps))
                med_gap = float(np.median(gaps))
                std_gap = float(np.std(gaps, ddof=0))
                min_gap = float(np.min(gaps))
                max_gap = float(np.max(gaps))
                cv_gap = std_gap / avg_gap if avg_gap > 0 else 0.0
                expected_next = last_tx + pd.Timedelta(days=avg_gap)
                days_overdue = (as_of_ts - expected_next).days
                regularity = 1.0 / (1.0 + cv_gap)
            else:
                avg_gap = med_gap = std_gap = min_gap = max_gap = np.nan
                cv_gap = np.nan
                days_overdue = np.nan
                regularity = np.nan

            rows.append({
                "customer_id": cid,
                "avg_days_between_tx": avg_gap,
                "median_days_between_tx": med_gap,
                "std_days_between_tx": std_gap,
                "min_days_between_tx": min_gap,
                "max_days_between_tx": max_gap,
                "cv_days_between_tx": cv_gap,
                "days_since_expected_tx": days_overdue,
                "purchase_regularity_score": regularity,
                "has_repeat_purchases": has_repeat,
            })

        result = pd.DataFrame(rows)[["customer_id"] + self._feature_names].copy()
        self._log_shape(result, "output")
        return result
