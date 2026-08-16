"""
src.features.base
=================
Foundation types shared across all feature transformers.

:class:`LeakageGuard`
    Enforces point-in-time correctness.  Every SQL query that feeds a
    transformer must pass through :meth:`~LeakageGuard.validate_query` to
    verify the WHERE clause contains the ``as_of_date`` sentinel, and every
    DataFrame passed to :meth:`~LeakageGuard.validate_dataframe` is checked
    for any ``transaction_date`` values on or after the observation date.

:class:`BaseTransformer`
    Abstract base class for all feature transformers.
    Every concrete transformer must implement:
    - ``fit_transform(raw_df, as_of_date)`` — compute features, return a
      customer-indexed DataFrame.
    - ``feature_names`` property — list of columns this transformer produces.

:class:`FeatureMatrix`
    Carries the full wide feature DataFrame plus provenance metadata:
    which transformers ran, the observation date, row/column counts, and any
    warnings raised during transformation.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Leakage Guard
# ──────────────────────────────────────────────────────────────────────────────


class DataLeakageError(Exception):
    """Raised when a potential data-leakage violation is detected."""


class LeakageGuard:
    """
    Enforces point-in-time feature correctness.

    Parameters
    ----------
    as_of_date:
        The observation date.  Features may only be computed from data
        strictly **before** this date (``transaction_date < as_of_date``).
    strict:
        If ``True`` (default), any leakage violation raises
        :class:`DataLeakageError`.  If ``False``, a warning is logged instead.
    """

    _DATE_PATTERN = re.compile(
        r"transaction_date\s*<\s*['\"]?\s*:as_of_date|"
        r"transaction_date\s*<\s*['\"]?\d{4}-\d{2}-\d{2}",
        re.IGNORECASE,
    )

    def __init__(self, as_of_date: date, strict: bool = True) -> None:
        self.as_of_date = as_of_date
        self.strict = strict

    def validate_query(self, sql: str, label: str = "query") -> None:
        """
        Verify that a SQL string contains a ``transaction_date < :as_of_date``
        filter.

        Parameters
        ----------
        sql:
            Raw SQL string to inspect.
        label:
            Descriptive name used in error messages.

        Raises
        ------
        DataLeakageError
            If ``strict=True`` and no temporal filter is found.
        """
        if not self._DATE_PATTERN.search(sql):
            msg = (
                f"[LeakageGuard] {label}: SQL does not contain "
                f"'transaction_date < :as_of_date' guard. "
                f"This may cause future data to leak into features."
            )
            if self.strict:
                raise DataLeakageError(msg)
            logger.warning(msg)

    def validate_dataframe(
        self,
        df: pd.DataFrame,
        date_col: str = "transaction_date",
        label: str = "DataFrame",
    ) -> None:
        """
        Verify that no row in ``df`` has a ``date_col`` on or after
        ``self.as_of_date``.

        Parameters
        ----------
        df:
            DataFrame to check.
        date_col:
            Name of the timestamp column.
        label:
            Descriptive name used in error messages.
        """
        if date_col not in df.columns:
            return

        dates = pd.to_datetime(df[date_col])
        cutoff = pd.Timestamp(self.as_of_date)
        leaking = (dates >= cutoff).sum()

        if leaking > 0:
            msg = (
                f"[LeakageGuard] {label}: {leaking} rows have "
                f"{date_col} >= {self.as_of_date} (as_of_date). "
                f"These rows MUST be excluded before feature computation."
            )
            if self.strict:
                raise DataLeakageError(msg)
            logger.warning(msg)
        else:
            logger.debug(
                "[LeakageGuard] {label}: OK — all {n} rows are before {d}",
                label=label,
                n=len(df),
                d=self.as_of_date,
            )

    def assert_window(self, window_days: int, lookback_days: int) -> None:
        """
        Assert that a rolling window does not exceed the maximum lookback.

        Prevents accidentally requesting a 365-day window when only 90 days
        of data are available (which would silently produce biased statistics).
        """
        if window_days > lookback_days:
            logger.warning(
                "[LeakageGuard] window_days={w} > lookback_days={lb} — "
                "rolling window extends beyond available history.",
                w=window_days,
                lb=lookback_days,
            )


# ──────────────────────────────────────────────────────────────────────────────
# Base Transformer
# ──────────────────────────────────────────────────────────────────────────────


class BaseTransformer(ABC):
    """
    Abstract base class for all Bakewell feature transformers.

    Every transformer receives the **raw transaction DataFrame** (already
    filtered to ``transaction_date < as_of_date`` by the pipeline) and
    returns a customer-indexed DataFrame of engineered features.

    Transformers must be stateless with respect to the training population —
    any population statistics (medians, quantile thresholds) must be computed
    from the same ``raw_df`` that is being transformed, **not** from a
    previously fitted state.  This ensures correct behaviour when the
    transformer is called for different ``as_of_date`` values.

    Parameters
    ----------
    name:
        Human-readable transformer name (used in logging and FeatureMatrix
        provenance).
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._feature_names: list[str] = []

    @abstractmethod
    def fit_transform(
        self,
        raw_df: pd.DataFrame,
        as_of_date: date,
    ) -> pd.DataFrame:
        """
        Compute features from ``raw_df`` as of ``as_of_date``.

        Parameters
        ----------
        raw_df:
            Pre-filtered transaction DataFrame.  Guaranteed to contain only
            rows where ``transaction_date < as_of_date``.
        as_of_date:
            Observation date — used for recency and window calculations.

        Returns
        -------
        pd.DataFrame
            One row per customer, indexed by ``customer_id``, with feature
            columns as defined by :attr:`feature_names`.
        """
        ...

    @property
    def feature_names(self) -> list[str]:
        """Names of columns produced by this transformer."""
        return self._feature_names

    def _log_shape(self, df: pd.DataFrame, stage: str = "") -> None:
        logger.debug(
            "[{name}] {stage} shape: {r} rows × {c} cols",
            name=self.name,
            stage=stage,
            r=len(df),
            c=len(df.columns),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Feature Matrix
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class FeatureMatrix:
    """
    The result of running the full feature engineering pipeline.

    Attributes
    ----------
    df:
        Wide feature DataFrame — one row per customer, one column per feature.
        Customer IDs are stored in the ``customer_id`` column (not the index).
    as_of_date:
        The observation date used to prevent data leakage.
    transformers_run:
        Ordered list of transformer names that contributed columns.
    feature_count:
        Total number of feature columns (excludes ``customer_id``).
    customer_count:
        Number of customers in the feature matrix.
    warnings:
        Non-fatal issues raised during transformation.
    metadata:
        Arbitrary key-value pairs for experiment tracking.
    """

    df: pd.DataFrame
    as_of_date: date
    transformers_run: list[str] = field(default_factory=list)
    feature_count: int = 0
    customer_count: int = 0
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.df.empty:
            self.customer_count = len(self.df)
            self.feature_count = len(
                [c for c in self.df.columns if c != "customer_id"]
            )

    def summary(self) -> str:
        return (
            f"FeatureMatrix(as_of={self.as_of_date}, "
            f"customers={self.customer_count}, "
            f"features={self.feature_count}, "
            f"transformers={len(self.transformers_run)})"
        )
