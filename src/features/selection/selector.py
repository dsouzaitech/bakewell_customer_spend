"""
src.features.selection.selector
=================================
Feature selection for the Bakewell platform.

Provides both **filter-based** and **model-based** selection methods that
operate on the wide feature DataFrame before it is saved to MySQL / Parquet.

Selection methods
-----------------
VarianceFilter
    Removes near-constant columns (variance < threshold).  Safe, fast,
    no model required.

CorrelationFilter
    Removes one of each pair of columns with Pearson |r| > threshold
    (keeps the first in alphabetical order to be deterministic).

MutualInfoSelector
    Ranks features by mutual information with a continuous target variable
    using sklearn.feature_selection.mutual_info_regression.  Only applicable
    when a target column is present.

FeatureSelector (orchestrator)
    Runs all three filters in sequence.  Returns the pruned DataFrame and a
    ``SelectionReport`` summarising what was dropped and why.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression, VarianceThreshold

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class SelectionReport:
    """Summary of features dropped by each selection stage."""

    original_count: int = 0
    final_count: int = 0
    dropped_variance: list[str] = field(default_factory=list)
    dropped_correlation: list[str] = field(default_factory=list)
    dropped_mi: list[str] = field(default_factory=list)
    kept_features: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"SelectionReport: {self.original_count} → {self.final_count} features. "
            f"Dropped: variance={len(self.dropped_variance)}, "
            f"corr={len(self.dropped_correlation)}, "
            f"mi={len(self.dropped_mi)}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Individual filters
# ──────────────────────────────────────────────────────────────────────────────


def _variance_filter(
    df: pd.DataFrame,
    threshold: float = 0.01,
    exclude: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Remove columns with variance < threshold."""
    exclude = exclude or []
    feature_cols = [c for c in df.columns if c not in exclude]
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    vt = VarianceThreshold(threshold=threshold)
    vt.fit(df[numeric_cols].fillna(0))
    low_var_mask = ~vt.get_support()
    dropped = [col for col, drop in zip(numeric_cols, low_var_mask) if drop]

    logger.info("[VarianceFilter] Dropping {n} low-variance cols: {c}", n=len(dropped), c=dropped[:5])
    return df.drop(columns=dropped), dropped


def _correlation_filter(
    df: pd.DataFrame,
    threshold: float = 0.95,
    exclude: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Remove one column from each highly correlated pair (|r| > threshold)."""
    exclude = exclude or []
    feature_cols = [c for c in df.columns if c not in exclude]
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) < 2:
        return df, []

    corr_matrix = df[numeric_cols].fillna(0).corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]

    logger.info(
        "[CorrelationFilter] Dropping {n} highly-correlated cols (|r|>{t}): {c}",
        n=len(to_drop), t=threshold, c=to_drop[:5],
    )
    return df.drop(columns=to_drop, errors="ignore"), to_drop


def _mutual_info_filter(
    df: pd.DataFrame,
    target: pd.Series,
    top_k: int = 50,
    exclude: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Keep the top_k features by mutual information with target."""
    exclude = exclude or []
    feature_cols = [c for c in df.columns if c not in exclude]
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) <= top_k:
        return df, []

    X = df[numeric_cols].fillna(0).values
    y = target.fillna(target.median()).values

    mi_scores = mutual_info_regression(X, y, random_state=42)
    mi_series = pd.Series(mi_scores, index=numeric_cols).sort_values(ascending=False)

    keep = set(mi_series.head(top_k).index)
    to_drop = [c for c in numeric_cols if c not in keep]

    logger.info(
        "[MISelector] Keeping top {k} of {n} numeric features by MI.",
        k=top_k, n=len(numeric_cols),
    )
    return df.drop(columns=to_drop, errors="ignore"), to_drop


# ──────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────────────────────────────────────


class FeatureSelector:
    """
    Runs variance → correlation → optional MI selection in sequence.

    Parameters
    ----------
    variance_threshold:
        Columns with variance below this are dropped.  Default 0.01.
    correlation_threshold:
        One of each pair with Pearson |r| above this is dropped.  Default 0.95.
    top_k_mi:
        If a target Series is provided, keep only the top-k features by MI.
        Set to None to skip MI selection.
    id_cols:
        Columns to exclude from all selection steps (e.g. ``["customer_id"]``).
    """

    def __init__(
        self,
        variance_threshold: float = 0.01,
        correlation_threshold: float = 0.95,
        top_k_mi: Optional[int] = 50,
        id_cols: list[str] | None = None,
    ) -> None:
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self.top_k_mi = top_k_mi
        self.id_cols = id_cols or ["customer_id"]

    def select(
        self,
        df: pd.DataFrame,
        target: Optional[pd.Series] = None,
    ) -> tuple[pd.DataFrame, SelectionReport]:
        """
        Apply all selection stages and return the pruned DataFrame.

        Parameters
        ----------
        df:
            Wide feature DataFrame (already scaled).
        target:
            Optional target variable (used for MI selection only).

        Returns
        -------
        (pruned_df, SelectionReport)
        """
        report = SelectionReport(original_count=len(df.columns) - len(self.id_cols))
        exclude = self.id_cols

        df, report.dropped_variance = _variance_filter(
            df, threshold=self.variance_threshold, exclude=exclude
        )
        df, report.dropped_correlation = _correlation_filter(
            df, threshold=self.correlation_threshold, exclude=exclude
        )

        if target is not None and self.top_k_mi is not None:
            df, report.dropped_mi = _mutual_info_filter(
                df, target=target, top_k=self.top_k_mi, exclude=exclude
            )

        report.kept_features = [c for c in df.columns if c not in exclude]
        report.final_count = len(report.kept_features)
        logger.info(report.summary())
        return df, report
