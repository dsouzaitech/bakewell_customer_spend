"""
src.features.transformers.growth
=================================
Quarter-over-quarter and year-over-year growth rate features.

Features produced
-----------------
qoq_spend_growth        (Q0 spend / Q-1 spend) - 1.  NaN if no Q-1 data.
yoy_spend_growth        (last 365d spend / prior 365d spend) - 1.
qoq_tx_growth           Transaction count growth, Q0 vs Q-1.
yoy_tx_growth           Transaction count growth, last 365d vs prior 365d.
spend_acceleration      qoq_spend_growth - previous_qoq_spend_growth  (2nd
                        derivative of spend; positive = accelerating growth).
cagr_1y                 Compound annual growth rate implied by 1-year window.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.features.base import BaseTransformer
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _growth(current: float, prior: float) -> float:
    if prior == 0 or np.isnan(prior):
        return np.nan
    return current / prior - 1.0


class GrowthRateTransformer(BaseTransformer):
    """Computes QoQ and YoY growth rates per customer."""

    def __init__(self) -> None:
        super().__init__(name="GrowthRateTransformer")
        self._feature_names = [
            "qoq_spend_growth", "yoy_spend_growth",
            "qoq_tx_growth", "yoy_tx_growth",
            "spend_acceleration", "cagr_1y",
        ]

    def fit_transform(self, raw_df: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
        if raw_df.empty:
            logger.warning("[GrowthRateTransformer] Empty input.")
            return pd.DataFrame(columns=["customer_id"] + self._feature_names)

        df = raw_df.copy()
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        df["net_amount"] = pd.to_numeric(df["net_amount"], errors="coerce").fillna(0.0)
        as_of_ts = pd.Timestamp(as_of_date)

        # ── Window boundaries ─────────────────────────────────────────────────
        # Year windows
        y1_start = as_of_ts - timedelta(days=365)
        y2_start = as_of_ts - timedelta(days=730)

        # Quarter windows (approx 91 days each)
        q0_start = as_of_ts - timedelta(days=91)
        q1_start = as_of_ts - timedelta(days=182)
        q2_start = as_of_ts - timedelta(days=273)

        def _window_agg(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
            mask = (df["transaction_date"] >= start_ts) & (df["transaction_date"] < end_ts)
            return (
                df[mask]
                .groupby("customer_id")
                .agg(spend=("net_amount", "sum"), tx_count=("net_amount", "count"))
            )

        q0_agg = _window_agg(q0_start, as_of_ts)
        q1_agg = _window_agg(q1_start, q0_start)
        q2_agg = _window_agg(q2_start, q1_start)  # for acceleration
        y1_agg = _window_agg(y1_start, as_of_ts)
        y2_agg = _window_agg(y2_start, y1_start)

        customer_ids = df["customer_id"].unique()
        rows: list[dict] = []

        for cid in customer_ids:
            def _get(agg: pd.DataFrame, col: str) -> float:
                if cid in agg.index:
                    return float(agg.loc[cid, col])
                return 0.0

            q0_spend = _get(q0_agg, "spend")
            q1_spend = _get(q1_agg, "spend")
            q2_spend = _get(q2_agg, "spend")
            q0_tx = _get(q0_agg, "tx_count")
            q1_tx = _get(q1_agg, "tx_count")
            y1_spend = _get(y1_agg, "spend")
            y2_spend = _get(y2_agg, "spend")
            y1_tx = _get(y1_agg, "tx_count")
            y2_tx = _get(y2_agg, "tx_count")

            qoq_g0 = _growth(q0_spend, q1_spend)
            qoq_g1 = _growth(q1_spend, q2_spend)
            acceleration = (
                qoq_g0 - qoq_g1
                if not (np.isnan(qoq_g0) or np.isnan(qoq_g1))
                else np.nan
            )

            # CAGR: (y1_spend / y2_spend)^1 - 1 over exactly 1 year
            cagr = _growth(y1_spend, y2_spend)

            rows.append({
                "customer_id": cid,
                "qoq_spend_growth": qoq_g0,
                "yoy_spend_growth": _growth(y1_spend, y2_spend),
                "qoq_tx_growth": _growth(q0_tx, q1_tx),
                "yoy_tx_growth": _growth(y1_tx, y2_tx),
                "spend_acceleration": acceleration,
                "cagr_1y": cagr,
            })

        result = pd.DataFrame(rows)[["customer_id"] + self._feature_names].copy()
        self._log_shape(result, "output")
        return result
