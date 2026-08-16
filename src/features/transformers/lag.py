"""
src.features.transformers.lag
==============================
Month-on-month lag features for spend behaviour.

Splits history into monthly buckets strictly before ``as_of_date``, then
produces period-over-period comparisons.  Customers with fewer than 2 months
of history receive NaN for ratio features (handled downstream by imputation).

Features produced (t = most recent full calendar month before as_of_date)
--------------------------------------------------------------------------
spend_m0            Net spend in month t.
spend_m1            Net spend in month t-1.
spend_m2            Net spend in month t-2.
spend_m3            Net spend in month t-3.
tx_count_m0         Transaction count in month t.
tx_count_m1         Transaction count in month t-1.
tx_count_m2         Transaction count in month t-2.
spend_mom_lag1      spend_m0 / spend_m1 - 1  (month-over-month growth rate).
spend_mom_lag2      spend_m1 / spend_m2 - 1.
spend_3m_avg        Mean of spend_m0, spend_m1, spend_m2.
spend_trend         Linear slope across [spend_m3, spend_m2, spend_m1, spend_m0].
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import linregress

from src.features.base import BaseTransformer
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Return numerator/denominator - 1, or NaN where denominator is 0."""
    return np.where(
        denominator != 0,
        numerator / denominator - 1,
        np.nan,
    )


class LagFeatureTransformer(BaseTransformer):
    """Generates month-lag spend and count features per customer."""

    def __init__(self, n_lags: int = 4) -> None:
        super().__init__(name="LagFeatureTransformer")
        self.n_lags = n_lags
        self._feature_names = [
            "spend_m0", "spend_m1", "spend_m2", "spend_m3",
            "tx_count_m0", "tx_count_m1", "tx_count_m2",
            "spend_mom_lag1", "spend_mom_lag2",
            "spend_3m_avg", "spend_trend",
        ]

    def fit_transform(self, raw_df: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
        if raw_df.empty:
            logger.warning("[LagFeatureTransformer] Empty input.")
            return pd.DataFrame(columns=["customer_id"] + self._feature_names)

        df = raw_df.copy()
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        df["net_amount"] = pd.to_numeric(df["net_amount"], errors="coerce").fillna(0.0)

        # Build period label:  e.g. "2024-03"
        df["period"] = df["transaction_date"].dt.to_period("M")

        # Determine most recent complete month (< as_of_date)
        as_of_period = pd.Period(as_of_date, freq="M") - 1  # last complete month

        monthly = (
            df.groupby(["customer_id", "period"])
            .agg(spend=("net_amount", "sum"), tx_count=("net_amount", "count"))
            .reset_index()
        )

        customer_ids = df["customer_id"].unique()
        rows: list[dict] = []

        for cid in customer_ids:
            cdata = monthly[monthly["customer_id"] == cid].copy()
            # Map period -> offset from as_of_period
            cdata["lag"] = (as_of_period - cdata["period"]).apply(
                lambda x: x.n if hasattr(x, "n") else int(x)
            )
            cdata = cdata[cdata["lag"] >= 0].sort_values("lag")

            row: dict = {"customer_id": cid}
            for i in range(self.n_lags):
                subset = cdata[cdata["lag"] == i]
                row[f"spend_m{i}"] = subset["spend"].sum() if not subset.empty else 0.0
                if i < 3:
                    row[f"tx_count_m{i}"] = (
                        subset["tx_count"].sum() if not subset.empty else 0
                    )

            row["spend_mom_lag1"] = _safe_ratio(
                pd.Series([row["spend_m0"]]), pd.Series([row["spend_m1"]])
            )[0]
            row["spend_mom_lag2"] = _safe_ratio(
                pd.Series([row["spend_m1"]]), pd.Series([row["spend_m2"]])
            )[0]
            row["spend_3m_avg"] = np.mean([row["spend_m0"], row["spend_m1"], row["spend_m2"]])

            # Linear trend across 4 months (index 3→0 oldest→newest)
            y = np.array([row[f"spend_m{i}"] for i in range(3, -1, -1)], dtype=float)
            if np.any(y != 0):
                slope, *_ = linregress(np.arange(4), y)
                row["spend_trend"] = float(slope)
            else:
                row["spend_trend"] = 0.0

            rows.append(row)

        result = pd.DataFrame(rows)[["customer_id"] + self._feature_names].copy()
        self._log_shape(result, "output")
        logger.info(
            "[LagFeatureTransformer] Produced {f} lag features for {n} customers.",
            f=len(self._feature_names), n=len(result),
        )
        return result
