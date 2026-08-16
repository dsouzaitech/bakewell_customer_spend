"""
src.prediction.preprocessor
=============================
Feature preprocessor for production inference -- Phase 8.

``FeaturePreprocessor``
    Loads customer features from the ``customer_features`` MySQL table and
    applies the **same** column selection and median imputation that
    ``TrainingDataLoader`` uses during training.

    This ensures that inference features are derived identically to training
    features, preventing train/serve skew.

    Steps:
    1. Query ``customer_features`` for the requested customer IDs (or all).
    2. Exclude identifier / timestamp columns (same ``_EXCLUDE_COLS`` set).
    3. Impute NaN with column medians; replace Inf with NaN first.
    4. Align columns to a reference feature list if provided.

``PreprocessedFeatures``
    Container returned by ``FeaturePreprocessor.prepare()``.

Column alignment
----------------
If ``LoadedModel.feature_names`` is non-empty, the preprocessor aligns the
output DataFrame to that exact ordered column list, inserting zero-filled
columns for any that are missing and dropping extras.  This guards against
schema drift between training and serving.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Same exclusion set as TrainingDataLoader -- must stay in sync
_EXCLUDE_COLS = {
    "id", "customer_id", "feature_date",
    "created_at", "updated_at",
}

_FEATURES_QUERY = """
SELECT
    cf.customer_id,
    cf.feature_date,
    cf.recency_days,
    cf.frequency_30d,
    cf.frequency_90d,
    cf.frequency_365d,
    cf.total_spend_30d,
    cf.total_spend_90d,
    cf.total_spend_365d,
    cf.avg_order_value_90d,
    cf.spend_per_day_365d,
    cf.unique_categories_90d,
    cf.discount_utilisation_rate,
    cf.tenure_days,
    cf.aov_vs_median_ratio,
    cf.spend_percentile,
    cf.rfm_recency_score,
    cf.rfm_frequency_score,
    cf.rfm_monetary_score
FROM customer_features cf
ORDER BY cf.customer_id, cf.feature_date DESC
"""

_FEATURES_QUERY_BY_IDS = """
SELECT
    cf.customer_id,
    cf.feature_date,
    cf.recency_days,
    cf.frequency_30d,
    cf.frequency_90d,
    cf.frequency_365d,
    cf.total_spend_30d,
    cf.total_spend_90d,
    cf.total_spend_365d,
    cf.avg_order_value_90d,
    cf.spend_per_day_365d,
    cf.unique_categories_90d,
    cf.discount_utilisation_rate,
    cf.tenure_days,
    cf.aov_vs_median_ratio,
    cf.spend_percentile,
    cf.rfm_recency_score,
    cf.rfm_frequency_score,
    cf.rfm_monetary_score
FROM customer_features cf
WHERE cf.customer_id IN :customer_ids
ORDER BY cf.customer_id, cf.feature_date DESC
"""


@dataclass
class PreprocessedFeatures:
    """
    Prepared feature matrix ready for model inference.

    Attributes
    ----------
    X:              Feature DataFrame aligned to training columns.
    customer_ids:   Ordered customer IDs matching rows of X.
    feature_names:  Column names of X.
    feature_date:   Most-recent feature_date per customer (for audit).
    n_customers:    Number of customers.
    """

    X: pd.DataFrame
    customer_ids: list[int]
    feature_names: list[str]
    feature_date: pd.Series
    n_customers: int = 0

    def __post_init__(self) -> None:
        self.n_customers = len(self.customer_ids)


class FeaturePreprocessor:
    """
    Load and preprocess customer features for inference.

    Parameters
    ----------
    engine:
        SQLAlchemy engine connected to the Bakewell database.
    reference_feature_names:
        Ordered feature names from the trained model.  When provided the
        output DataFrame is aligned to this list (missing cols filled with 0,
        extras dropped).  Pass an empty list to skip alignment.
    """

    def __init__(
        self,
        engine: Engine,
        reference_feature_names: list[str] | None = None,
    ) -> None:
        self.engine = engine
        self.reference_feature_names = reference_feature_names or []

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def prepare(
        self,
        customer_ids: list[int] | None = None,
    ) -> PreprocessedFeatures:
        """
        Load features and return a ready-to-score :class:`PreprocessedFeatures`.

        Parameters
        ----------
        customer_ids:
            Specific customer IDs to score.  ``None`` loads all customers.

        Returns
        -------
        PreprocessedFeatures

        Raises
        ------
        ValueError
            If the feature table is empty or no customers are found.
        """
        df = self._load_features(customer_ids)
        if df.empty:
            raise ValueError(
                "No rows returned from customer_features. "
                "Run 'uv run main.py feature-engineering run' first."
            )

        # Keep only the most recent feature_date per customer
        df = df.sort_values(["customer_id", "feature_date"], ascending=[True, False])
        df = df.drop_duplicates(subset="customer_id", keep="first")

        customer_ids_out = df["customer_id"].tolist()
        feature_date_out = df["feature_date"]

        # Select feature columns (same logic as TrainingDataLoader)
        feature_cols = [c for c in df.columns if c not in _EXCLUDE_COLS]
        X = df[feature_cols].copy()

        # Clean: replace Inf, impute medians
        X = self._clean(X)

        # Align to training feature names if provided
        if self.reference_feature_names:
            X = self._align(X, self.reference_feature_names)

        logger.info(
            "[Preprocessor] Prepared {n} customers x {f} features.",
            n=len(X), f=X.shape[1],
        )

        return PreprocessedFeatures(
            X=X,
            customer_ids=customer_ids_out,
            feature_names=list(X.columns),
            feature_date=feature_date_out.reset_index(drop=True),
        )

    def prepare_from_dataframe(
        self,
        df: pd.DataFrame,
    ) -> PreprocessedFeatures:
        """
        Preprocess an externally provided feature DataFrame.

        Useful for scoring data that is not yet in MySQL (e.g. uploaded CSV).

        Parameters
        ----------
        df:
            Must contain a ``customer_id`` column plus feature columns.

        Returns
        -------
        PreprocessedFeatures
        """
        if "customer_id" not in df.columns:
            raise ValueError("DataFrame must have a 'customer_id' column.")

        customer_ids = df["customer_id"].tolist()
        feature_date = df.get("feature_date", pd.Series(["N/A"] * len(df)))
        feature_cols = [c for c in df.columns if c not in _EXCLUDE_COLS]
        X = df[feature_cols].copy()
        X = self._clean(X)

        if self.reference_feature_names:
            X = self._align(X, self.reference_feature_names)

        return PreprocessedFeatures(
            X=X,
            customer_ids=customer_ids,
            feature_names=list(X.columns),
            feature_date=feature_date.reset_index(drop=True),
        )

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _load_features(self, customer_ids: list[int] | None) -> pd.DataFrame:
        """Query customer_features from MySQL."""
        with self.engine.connect() as conn:
            if customer_ids:
                df = pd.read_sql(
                    text(_FEATURES_QUERY_BY_IDS),
                    conn,
                    params={"customer_ids": tuple(customer_ids)},
                )
            else:
                df = pd.read_sql(text(_FEATURES_QUERY), conn)
        logger.info(
            "[Preprocessor] Loaded {n} rows from customer_features.", n=len(df)
        )
        return df

    def _clean(self, X: pd.DataFrame) -> pd.DataFrame:
        """Replace Inf with NaN, impute NaN with column medians."""
        numeric = X.select_dtypes(include=[np.number]).columns
        X[numeric] = X[numeric].replace([np.inf, -np.inf], np.nan)
        medians = X[numeric].median()
        X[numeric] = X[numeric].fillna(medians)
        return X

    def _align(self, X: pd.DataFrame, ref_cols: list[str]) -> pd.DataFrame:
        """Align X to the reference column order; fill missing cols with 0."""
        missing = set(ref_cols) - set(X.columns)
        if missing:
            logger.warning(
                "[Preprocessor] {n} feature(s) missing from inference data; "
                "filling with 0: {cols}",
                n=len(missing), cols=sorted(missing),
            )
            for col in missing:
                X[col] = 0.0
        # Reorder + drop extras
        return X[ref_cols]
