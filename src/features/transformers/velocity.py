"""
src.features.transformers.velocity
=====================================
Purchase velocity and acceleration features.

Velocity measures **rate of purchasing** over short recent windows.
Comparing different windows reveals whether a customer is speeding up or
slowing down relative to their own historical baseline.

Features produced
-----------------
tx_velocity_7d          Transactions in last 7 days.
tx_velocity_14d         Transactions in last 14 days.
tx_velocity_30d         Transactions in last 30 days (alias of rolling.tx_count_30d
                        but included here for self-contained comparison).
spend_velocity_7d       Net spend in last 7 days.
spend_velocity_14d      Net spend in last 14 days.
velocity_ratio_7_30     tx_velocity_7d / (tx_count_30d / 30 * 7).
                        > 1 ⟹ buying faster than 30-day average.
velocity_ratio_14_30    tx_velocity_14d / (tx_count_30d / 30 * 14).
velocity_trend          Linear slope of weekly transaction counts (last 4 weeks).
burst_score             Max transactions in any single day (buying spike detector).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.stats import linregress

from src.features.base import BaseTransformer
from src.utils.logging import get_logger

logger = get_logger(__name__)


class PurchaseVelocityTransformer(BaseTransformer):
    """Generates short-window purchase velocity features per customer."""

    def __init__(self) -> None:
        super().__init__(name="PurchaseVelocityTransformer")
        self._feature_names = [
            "tx_velocity_7d", "tx_velocity_14d", "tx_velocity_30d",
            "spend_velocity_7d", "spend_velocity_14d",
            "velocity_ratio_7_30", "velocity_ratio_14_30",
            "velocity_trend", "burst_score",
        ]

    def fit_transform(self, raw_df: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
        if raw_df.empty:
            logger.warning("[PurchaseVelocityTransformer] Empty input.")
            return pd.DataFrame(columns=["customer_id"] + self._feature_names)

        df = raw_df.copy()
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        df["net_amount"] = pd.to_numeric(df["net_amount"], errors="coerce").fillna(0.0)
        as_of_ts = pd.Timestamp(as_of_date)

        def _window(days: int) -> pd.DataFrame:
            mask = df["transaction_date"] >= (as_of_ts - timedelta(days=days))
            return (
                df[mask]
                .groupby("customer_id")
                .agg(tx_count=("net_amount", "count"), spend=("net_amount", "sum"))
            )

        w7 = _window(7)
        w14 = _window(14)
        w30 = _window(30)

        # Burst: max transactions on any single day
        df["date_only"] = df["transaction_date"].dt.date
        burst = (
            df.groupby(["customer_id", "date_only"])
            .size()
            .groupby(level="customer_id")
            .max()
            .rename("burst_score")
        )

        # Weekly velocity trend: weeks 4, 3, 2, 1 before as_of_date
        week_counts: dict[int, pd.Series] = {}
        for w in range(4, 0, -1):
            start = as_of_ts - timedelta(days=7 * w)
            end = as_of_ts - timedelta(days=7 * (w - 1))
            mask = (df["transaction_date"] >= start) & (df["transaction_date"] < end)
            week_counts[w] = (
                df[mask].groupby("customer_id").size().rename(f"week_{w}")
            )

        customer_ids = df["customer_id"].unique()
        rows: list[dict] = []

        for cid in customer_ids:
            def _g(agg: pd.DataFrame, col: str) -> float:
                return float(agg.loc[cid, col]) if cid in agg.index else 0.0

            tx7 = _g(w7, "tx_count")
            tx14 = _g(w14, "tx_count")
            tx30 = _g(w30, "tx_count")
            sp7 = _g(w7, "spend")
            sp14 = _g(w14, "spend")
            burst_val = float(burst.get(cid, 1))

            # Velocity ratios vs 30d baseline
            baseline_7 = (tx30 / 30) * 7 if tx30 > 0 else np.nan
            baseline_14 = (tx30 / 30) * 14 if tx30 > 0 else np.nan
            ratio_7 = tx7 / baseline_7 if baseline_7 and baseline_7 > 0 else np.nan
            ratio_14 = tx14 / baseline_14 if baseline_14 and baseline_14 > 0 else np.nan

            # Weekly trend
            wvec = np.array(
                [float(week_counts[w].get(cid, 0)) for w in range(4, 0, -1)], dtype=float
            )
            if wvec.sum() > 0:
                slope, *_ = linregress(np.arange(4), wvec)
                vel_trend = float(slope)
            else:
                vel_trend = 0.0

            rows.append({
                "customer_id": cid,
                "tx_velocity_7d": tx7,
                "tx_velocity_14d": tx14,
                "tx_velocity_30d": tx30,
                "spend_velocity_7d": sp7,
                "spend_velocity_14d": sp14,
                "velocity_ratio_7_30": ratio_7,
                "velocity_ratio_14_30": ratio_14,
                "velocity_trend": vel_trend,
                "burst_score": burst_val,
            })

        result = pd.DataFrame(rows)[["customer_id"] + self._feature_names].copy()
        self._log_shape(result, "output")
        return result
