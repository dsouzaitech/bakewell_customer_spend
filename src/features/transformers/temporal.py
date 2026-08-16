"""
src.features.transformers.temporal
=====================================
Time-based behavioural features derived from *when* a customer buys.

These features capture purchasing patterns that may differ by day-of-week,
time-of-day, or calendar period.  They use the full pre-cutoff history so
they benefit from longer tenures.

Features produced
-----------------
pct_weekend_tx          Fraction of transactions on Saturday/Sunday.
pct_weekday_tx          1 - pct_weekend_tx.
preferred_dow           Mode day-of-week (0=Mon … 6=Sun) of purchases.
pct_q1_tx               Fraction of transactions in calendar Q1 (Jan-Mar).
pct_q2_tx               Fraction of transactions in calendar Q2 (Apr-Jun).
pct_q3_tx               Fraction of transactions in calendar Q3 (Jul-Sep).
pct_q4_tx               Fraction of transactions in calendar Q4 (Oct-Dec).
days_since_last_q4_tx   Days to last Q4 transaction (seasonal signal).
holiday_season_buyer    1 if customer has any Nov-Dec transactions.
months_active_in_year   Count of distinct calendar months with a transaction
                        (within the 365 days before as_of_date).
recency_segment         0=inactive (>180d), 1=at_risk (91-180d), 2=active (<91d).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.features.base import BaseTransformer
from src.utils.logging import get_logger

logger = get_logger(__name__)


class TemporalBehaviourTransformer(BaseTransformer):
    """Generates calendar and timing features from transaction history."""

    def __init__(self) -> None:
        super().__init__(name="TemporalBehaviourTransformer")
        self._feature_names = [
            "pct_weekend_tx", "pct_weekday_tx", "preferred_dow",
            "pct_q1_tx", "pct_q2_tx", "pct_q3_tx", "pct_q4_tx",
            "days_since_last_q4_tx", "holiday_season_buyer",
            "months_active_in_year", "recency_segment",
        ]

    def fit_transform(self, raw_df: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
        if raw_df.empty:
            logger.warning("[TemporalBehaviourTransformer] Empty input.")
            return pd.DataFrame(columns=["customer_id"] + self._feature_names)

        df = raw_df.copy()
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        as_of_ts = pd.Timestamp(as_of_date)

        df["dow"] = df["transaction_date"].dt.dayofweek          # 0=Mon
        df["is_weekend"] = df["dow"].isin([5, 6]).astype(int)
        df["month"] = df["transaction_date"].dt.month
        df["quarter"] = df["transaction_date"].dt.quarter
        df["is_q4"] = (df["quarter"] == 4).astype(int)
        df["is_holiday"] = df["month"].isin([11, 12]).astype(int)

        # 365-day window for months_active_in_year
        year_mask = df["transaction_date"] >= (as_of_ts - timedelta(days=365))
        df_year = df[year_mask]

        rows: list[dict] = []

        for cid, group in df.groupby("customer_id"):
            n = len(group)
            pct_weekend = group["is_weekend"].mean()
            preferred_dow = int(group["dow"].mode().iloc[0]) if n > 0 else -1

            q_counts = group["quarter"].value_counts()
            total = n if n > 0 else 1

            pct_q = {q: q_counts.get(q, 0) / total for q in [1, 2, 3, 4]}

            # Days since last Q4 transaction
            q4_dates = group[group["is_q4"] == 1]["transaction_date"]
            if not q4_dates.empty:
                last_q4 = q4_dates.max()
                days_since_q4 = float((as_of_ts - last_q4).days)
            else:
                days_since_q4 = np.nan

            holiday_buyer = int(group["is_holiday"].any())

            # Months active in last 365d
            cid_year = df_year[df_year["customer_id"] == cid]
            months_active = cid_year["transaction_date"].dt.month.nunique() if not cid_year.empty else 0

            # Recency segment
            last_tx = group["transaction_date"].max()
            recency_days = (as_of_ts - last_tx).days
            if recency_days > 180:
                recency_seg = 0  # inactive
            elif recency_days > 90:
                recency_seg = 1  # at_risk
            else:
                recency_seg = 2  # active

            rows.append({
                "customer_id": cid,
                "pct_weekend_tx": float(pct_weekend),
                "pct_weekday_tx": float(1.0 - pct_weekend),
                "preferred_dow": preferred_dow,
                "pct_q1_tx": pct_q[1],
                "pct_q2_tx": pct_q[2],
                "pct_q3_tx": pct_q[3],
                "pct_q4_tx": pct_q[4],
                "days_since_last_q4_tx": days_since_q4,
                "holiday_season_buyer": holiday_buyer,
                "months_active_in_year": months_active,
                "recency_segment": recency_seg,
            })

        result = pd.DataFrame(rows)[["customer_id"] + self._feature_names].copy()
        self._log_shape(result, "output")
        return result
