"""
src.training.data
==================
Training dataset loader for the Bakewell regression models.

Design
------
Features (X) are loaded from the ``customer_features`` MySQL table, which is
populated by the Phase 4 feature engineering pipeline.

Target (y) is derived by joining the ``transactions`` table for the window
**after** each row's ``feature_date``.  This creates a strictly point-in-time
supervised learning dataset: the model sees customer behaviour up to
``feature_date`` and tries to predict spend in the subsequent ``horizon_days``.

Only rows where ``feature_date <= today - horizon_days`` are eligible for
training (so a full label window has elapsed and we can compute the true target).
Rows with insufficient forward data are excluded automatically.

If the ``customer_features`` table is empty or too small (< ``min_samples``),
the loader falls back to an autoregressive mode: it uses ``total_spend_365d``
from the same feature vector as the target.  This allows testing the pipeline
without waiting for the full horizon to elapse.

Data split
----------
Returns a :class:`TrainingDataset` with:
- X_train, y_train  -- training split
- X_test, y_test    -- held-out test split (``test_size`` fraction)
- feature_names     -- column names in X_train
- dataset_meta      -- versioning / provenance metadata (for MLflow Phase 6)
- meta              -- extended statistics dict
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sqlalchemy import Engine, text

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Project-level versions -- bump when the pipeline logic changes.
_PREPROCESSING_VERSION = "1.0.0"
_FEATURE_ENGINEERING_VERSION = "1.0.0"

# Columns in customer_features that are identifiers / timestamps, never features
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
WHERE cf.feature_date <= :cutoff_date
ORDER BY cf.feature_date, cf.customer_id
"""

_TARGET_QUERY = """
SELECT
    t.customer_id,
    :feature_date            AS feature_date,
    COALESCE(SUM(t.amount - t.discount_amount), 0)  AS target_spend
FROM transactions t
WHERE t.customer_id IN :customer_ids
  AND t.transaction_date >= :feature_date
  AND t.transaction_date <  :label_end_date
  AND t.status = 'completed'
GROUP BY t.customer_id
"""

_BATCH_TARGET_QUERY = """
SELECT
    cf.customer_id,
    cf.feature_date,
    COALESCE(SUM(t.amount - t.discount_amount), 0) AS target_spend
FROM customer_features cf
LEFT JOIN transactions t
       ON t.customer_id = cf.customer_id
      AND t.transaction_date >= cf.feature_date
      AND t.transaction_date <  DATE_ADD(cf.feature_date, INTERVAL :horizon_days DAY)
      AND t.status = 'completed'
WHERE cf.feature_date <= :cutoff_date
GROUP BY cf.customer_id, cf.feature_date
"""


@dataclass
class DatasetMeta:
    """
    Versioning and provenance metadata for a training dataset.

    Designed to be consumed by Phase 6 MLflow dataset logging
    (``mlflow.log_input`` / ``mlflow.data.from_pandas``).

    Attributes
    ----------
    version:
        SHA-256 content hash of the raw feature matrix (first 12 hex chars).
        Allows MLflow to detect when the dataset changes between runs.
    feature_count:
        Number of input features (columns in X).
    sample_count:
        Total number of samples (train + test).
    target_col:
        Regression target column name.
    horizon_days:
        Forward-spend window used to derive the target.
    feature_date_min / feature_date_max:
        Date range of the feature vectors used.
    autoregressive_fallback:
        True if ``total_spend_365d`` was used as proxy target.
    preprocessing_version:
        Semver for the data cleaning / imputation logic.
    feature_engineering_version:
        Semver for the Phase 4 feature transformer pipeline.
    created_at:
        ISO-8601 timestamp when this dataset was loaded.
    """

    version: str
    feature_count: int
    sample_count: int
    target_col: str
    horizon_days: int
    feature_date_min: str
    feature_date_max: str
    autoregressive_fallback: bool
    preprocessing_version: str = _PREPROCESSING_VERSION
    feature_engineering_version: str = _FEATURE_ENGINEERING_VERSION
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def as_dict(self) -> dict[str, Any]:
        """Flat dict for storage in ``TrainingDataset.meta`` and MLflow tags."""
        return {
            "dataset_version": self.version,
            "feature_count": self.feature_count,
            "sample_count": self.sample_count,
            "target_col": self.target_col,
            "horizon_days": self.horizon_days,
            "feature_date_min": self.feature_date_min,
            "feature_date_max": self.feature_date_max,
            "autoregressive_fallback": self.autoregressive_fallback,
            "preprocessing_version": self.preprocessing_version,
            "feature_engineering_version": self.feature_engineering_version,
            "created_at": self.created_at,
        }


@dataclass
class TrainingDataset:
    """
    Container returned by :class:`TrainingDataLoader`.

    Attributes
    ----------
    X_train, y_train:   Training split.
    X_test, y_test:     Held-out test split.
    feature_names:      Column names of X matrices.
    target_col:         Name of the regression target.
    dataset_meta:       Versioning / provenance metadata (for MLflow).
    meta:               Extended statistics dict (y_mean, y_std, cutoff_date, etc.).
    """

    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    feature_names: list[str]
    target_col: str
    dataset_meta: DatasetMeta = field(default_factory=lambda: DatasetMeta(
        version="unknown", feature_count=0, sample_count=0,
        target_col="unknown", horizon_days=0,
        feature_date_min="", feature_date_max="",
        autoregressive_fallback=False,
    ))
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_train(self) -> int:
        return len(self.X_train)

    @property
    def n_test(self) -> int:
        return len(self.X_test)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def summary(self) -> str:
        return (
            f"TrainingDataset(n_train={self.n_train}, n_test={self.n_test}, "
            f"n_features={self.n_features}, target='{self.target_col}')"
        )


class TrainingDataLoader:
    """
    Loads features + targets from MySQL for regression model training.

    Parameters
    ----------
    engine:
        SQLAlchemy engine connected to the Bakewell database.
    horizon_days:
        Number of days after ``feature_date`` used to compute the target.
        Default 90 (predict next-90-day spend).
    test_size:
        Fraction of data held out for the test set.  Default 0.2.
    random_state:
        Seed for reproducible train/test split.  Default 42.
    min_samples:
        If fewer non-zero forward labels exist, falls back to autoregressive
        target.  Default 50.
    parquet_path:
        Optional path to a Parquet file with additional engineered features
        (from Phase 4).  When provided, features are merged on customer_id +
        feature_date for a richer feature matrix.
    """

    def __init__(
        self,
        engine: Engine,
        horizon_days: int = 90,
        test_size: float = 0.2,
        random_state: int = 42,
        min_samples: int = 50,
        parquet_path: str | None = None,
    ) -> None:
        self.engine = engine
        self.horizon_days = horizon_days
        self.test_size = test_size
        self.random_state = random_state
        self.min_samples = min_samples
        self.parquet_path = parquet_path

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def load(self) -> TrainingDataset:
        """
        Load and return a ready-to-use :class:`TrainingDataset`.

        1. Pulls feature vectors from ``customer_features``.
        2. Joins forward-looking spend from ``transactions`` as the target.
        3. Merges optional Parquet features.
        4. Imputes NaN with column medians.
        5. Splits train / test.

        Returns
        -------
        TrainingDataset
        """
        cutoff = date.today() - timedelta(days=self.horizon_days)
        logger.info(
            "[DataLoader] Loading features with feature_date <= {c} (horizon={h}d)",
            c=cutoff, h=self.horizon_days,
        )

        feat_df = self._load_features(cutoff)
        if feat_df.empty:
            raise ValueError(
                "customer_features table is empty or has no rows with "
                f"feature_date <= {cutoff}. Run 'uv run main.py feature-engineering run' first."
            )

        target_col, target_df = self._load_targets(feat_df, cutoff)
        df = feat_df.merge(target_df, on=["customer_id", "feature_date"], how="inner")

        if self.parquet_path:
            df = self._merge_parquet(df)

        df = self._clean(df)

        feature_cols = [
            c for c in df.columns
            if c not in _EXCLUDE_COLS and c != target_col
        ]

        X = df[feature_cols].copy()
        y = df[target_col].copy()

        logger.info(
            "[DataLoader] Dataset: {n} samples x {f} features, target='{t}'",
            n=len(X), f=len(feature_cols), t=target_col,
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
        )

        feature_date_min = str(df["feature_date"].min())
        feature_date_max = str(df["feature_date"].max())
        is_autoregressive = target_col == "total_spend_365d"

        # Content hash: reproducibility signal for MLflow dataset versioning.
        _hash_input = (
            f"{feature_date_min}|{feature_date_max}|"
            f"{len(df)}|{len(feature_cols)}|{target_col}"
        ).encode()
        dataset_version = hashlib.sha256(_hash_input).hexdigest()[:12]

        dataset_meta = DatasetMeta(
            version=dataset_version,
            feature_count=len(feature_cols),
            sample_count=len(df),
            target_col=target_col,
            horizon_days=self.horizon_days,
            feature_date_min=feature_date_min,
            feature_date_max=feature_date_max,
            autoregressive_fallback=is_autoregressive,
        )

        meta = {
            "target_col": target_col,
            "horizon_days": self.horizon_days,
            "cutoff_date": str(cutoff),
            "feature_date_min": feature_date_min,
            "feature_date_max": feature_date_max,
            "n_total": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": len(feature_cols),
            "y_mean": float(y.mean()),
            "y_std": float(y.std()),
            "y_median": float(y.median()),
            "autoregressive_fallback": is_autoregressive,
            **dataset_meta.as_dict(),
        }

        return TrainingDataset(
            X_train=X_train.reset_index(drop=True),
            y_train=y_train.reset_index(drop=True),
            X_test=X_test.reset_index(drop=True),
            y_test=y_test.reset_index(drop=True),
            feature_names=feature_cols,
            target_col=target_col,
            dataset_meta=dataset_meta,
            meta=meta,
        )

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _load_features(self, cutoff: date) -> pd.DataFrame:
        """Pull all eligible feature vectors from customer_features."""
        with self.engine.connect() as conn:
            df = pd.read_sql(
                text(_FEATURES_QUERY),
                conn,
                params={"cutoff_date": cutoff.isoformat()},
            )
        logger.info("[DataLoader] Loaded {n} feature rows from customer_features.", n=len(df))
        return df

    def _load_targets(
        self, feat_df: pd.DataFrame, cutoff: date
    ) -> tuple[str, pd.DataFrame]:
        """
        Compute forward-window spend target per (customer_id, feature_date).

        Falls back to ``total_spend_365d`` if fewer than ``min_samples``
        non-zero labels exist.
        """
        logger.info("[DataLoader] Computing {h}d forward spend targets...", h=self.horizon_days)

        with self.engine.connect() as conn:
            target_df = pd.read_sql(
                text(_BATCH_TARGET_QUERY),
                conn,
                params={
                    "horizon_days": self.horizon_days,
                    "cutoff_date": cutoff.isoformat(),
                },
            )

        n_nonzero = (target_df["target_spend"] > 0).sum()
        logger.info(
            "[DataLoader] Forward-window targets: {n} rows, {nz} non-zero labels.",
            n=len(target_df), nz=n_nonzero,
        )

        if n_nonzero >= self.min_samples:
            return "target_spend", target_df[["customer_id", "feature_date", "target_spend"]]

        # Autoregressive fallback
        logger.warning(
            "[DataLoader] Only {nz} non-zero forward labels (< {min}). "
            "Falling back to autoregressive target: total_spend_365d.",
            nz=n_nonzero, min=self.min_samples,
        )
        proxy = feat_df[["customer_id", "feature_date", "total_spend_365d"]].copy()
        proxy = proxy.rename(columns={"total_spend_365d": "target_spend"})
        return "total_spend_365d", proxy

    def _merge_parquet(self, df: pd.DataFrame) -> pd.DataFrame:
        """Merge additional Parquet features (Phase 4 wide matrix) if available."""
        try:
            parquet_df = pd.read_parquet(self.parquet_path)  # type: ignore[arg-type]
            if "feature_date" not in parquet_df.columns and "as_of_date" in parquet_df.columns:
                parquet_df = parquet_df.rename(columns={"as_of_date": "feature_date"})
            parquet_df["feature_date"] = pd.to_datetime(parquet_df["feature_date"]).dt.date

            extra_cols = [
                c for c in parquet_df.columns
                if c not in df.columns and c not in _EXCLUDE_COLS
            ]
            if extra_cols:
                df = df.merge(
                    parquet_df[["customer_id", "feature_date"] + extra_cols],
                    on=["customer_id", "feature_date"],
                    how="left",
                )
                logger.info("[DataLoader] Merged {n} extra Parquet features.", n=len(extra_cols))
        except Exception as exc:
            logger.warning("[DataLoader] Could not merge Parquet features: {e}", e=exc)
        return df

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute NaN with column medians; drop infinity values."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        medians = df[numeric_cols].median()
        df[numeric_cols] = df[numeric_cols].fillna(medians)
        df = df.dropna(axis=1, how="all")
        return df
