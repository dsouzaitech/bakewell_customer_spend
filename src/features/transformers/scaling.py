"""
src.features.transformers.scaling
===================================
Feature scaling transformer.

Applies per-column scaling to numeric feature columns in the wide feature
DataFrame.  The scaler is **fit on the current cohort only** — never on a
pre-saved state — so it remains correct across any ``as_of_date``.

Columns that are binary flags (0/1) or ordinal scores (e.g. rfm_r_score) are
detected and **excluded** from scaling.

Scaling strategies
------------------
* ``robust``     — RobustScaler (median / IQR).  Default.  Best for financial
                   data with long tails.
* ``standard``   — StandardScaler (z-score).
* ``minmax``     — MinMaxScaler (0-1 range).

The ``customer_id`` column is always preserved without modification.

Usage
-----
From the pipeline, call:

    scaled_df = ScalingTransformer(strategy="robust").fit_transform(
        wide_df, as_of_date
    )

The transformer accepts a *wide* feature DataFrame (already merged from all
other transformers) rather than the raw transaction DataFrame, because scaling
must happen after feature construction.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from src.features.base import BaseTransformer
from src.utils.logging import get_logger

logger = get_logger(__name__)

ScalingStrategy = Literal["robust", "standard", "minmax"]

_EXCLUDE_PATTERNS = (
    "customer_id", "_score", "_flag", "_enc", "_segment",
    "is_", "has_", "preferred_",
    "burst_score",  # ordinal, not continuous
)


def _is_scaleable(col: str, series: pd.Series) -> bool:
    """Return True if column should be scaled."""
    for pat in _EXCLUDE_PATTERNS:
        if pat in col:
            return False
    # Binary columns
    unique_vals = series.dropna().unique()
    if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
        return False
    return True


class ScalingTransformer(BaseTransformer):
    """
    Scales numeric feature columns in the merged wide DataFrame.

    Parameters
    ----------
    strategy:
        One of ``"robust"`` (default), ``"standard"``, or ``"minmax"``.
    copy:
        Return a copy; never mutate the input DataFrame.
    """

    def __init__(
        self,
        strategy: ScalingStrategy = "robust",
        copy: bool = True,
    ) -> None:
        super().__init__(name="ScalingTransformer")
        self.strategy = strategy
        self.copy = copy
        self._scaled_columns: list[str] = []

    def fit_transform(self, raw_df: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
        """
        Fit a scaler on ``raw_df`` and return the scaled DataFrame.

        NOTE: ``raw_df`` here is the **wide feature DataFrame**, not the raw
        transaction table.  The pipeline passes it after merging all other
        transformers.
        """
        if raw_df.empty:
            logger.warning("[ScalingTransformer] Empty input.")
            return raw_df.copy() if self.copy else raw_df

        df = raw_df.copy() if self.copy else raw_df

        scaleable_cols = [
            col for col in df.columns if col != "customer_id" and _is_scaleable(col, df[col])
        ]
        self._scaled_columns = scaleable_cols
        self._feature_names = scaleable_cols

        if not scaleable_cols:
            logger.warning("[ScalingTransformer] No scaleable columns found.")
            return df

        X = df[scaleable_cols].values.astype(np.float64)

        # Replace infinities with NaN before scaling
        X = np.where(np.isinf(X), np.nan, X)

        # Fill NaN with column median for scaling (NaN handling)
        col_medians = np.nanmedian(X, axis=0)
        nan_mask = np.isnan(X)
        X[nan_mask] = np.take(col_medians, np.where(nan_mask)[1])

        scaler: RobustScaler | StandardScaler | MinMaxScaler
        if self.strategy == "robust":
            scaler = RobustScaler()
        elif self.strategy == "standard":
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler()

        X_scaled = scaler.fit_transform(X)
        df[scaleable_cols] = X_scaled

        logger.info(
            "[ScalingTransformer] Scaled {n} columns using '{s}' strategy.",
            n=len(scaleable_cols), s=self.strategy,
        )
        self._log_shape(df, "scaled output")
        return df

    @property
    def scaled_columns(self) -> list[str]:
        """Columns that were scaled in the last call."""
        return self._scaled_columns
