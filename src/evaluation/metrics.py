"""
src.evaluation.metrics
=======================
Core regression evaluation metrics for Phase 7.

Provides:
    compute_metrics(y_true, y_pred, split) -> EvaluationMetrics
    EvaluationMetrics dataclass: RMSE, MAE, MAPE, R2

MAPE notes
----------
Mean Absolute Percentage Error is undefined for zero-valued targets.
Rows where ``y_true == 0`` are excluded from the MAPE calculation.
If all targets are zero, MAPE is reported as ``None``.

MAPE is expressed as a percentage (0-100), not a fraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class EvaluationMetrics:
    """
    Regression evaluation metrics for a single model / split.

    Attributes
    ----------
    rmse:       Root mean squared error.
    mae:        Mean absolute error.
    mape:       Mean absolute percentage error (%). None if all y_true == 0.
    r2:         Coefficient of determination (R-squared).
    n_samples:  Number of samples used.
    split:      Dataset split identifier (e.g. ``"test"``, ``"train"``).
    model_name: Name of the evaluated model (informational).
    """

    rmse: float
    mae: float
    mape: float | None
    r2: float
    n_samples: int
    split: str
    model_name: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Flat dict keyed with split prefix, suitable for MLflow logging."""
        prefix = self.split
        return {
            f"{prefix}_rmse":     round(self.rmse, 6),
            f"{prefix}_mae":      round(self.mae, 6),
            f"{prefix}_mape":     round(self.mape, 4) if self.mape is not None else None,
            f"{prefix}_r2":       round(self.r2, 6),
            f"{prefix}_n_samples": self.n_samples,
        }

    def as_flat_dict(self) -> dict[str, float | None]:
        """Flat dict without prefix -- for MySQL insertion."""
        return {
            "rmse":      round(self.rmse, 6),
            "mae":       round(self.mae, 6),
            "mape":      round(self.mape, 4) if self.mape is not None else None,
            "r2":        round(self.r2, 6),
            "n_samples": self.n_samples,
        }

    def __str__(self) -> str:
        mape_str = f"{self.mape:.2f}%" if self.mape is not None else "N/A"
        return (
            f"[{self.split.upper()}] RMSE={self.rmse:.4f} "
            f"MAE={self.mae:.4f} MAPE={mape_str} R2={self.r2:.4f} "
            f"(n={self.n_samples})"
        )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split: str = "test",
    model_name: str = "",
) -> EvaluationMetrics:
    """
    Compute RMSE, MAE, MAPE, and R2 for a set of predictions.

    Parameters
    ----------
    y_true:     Ground-truth target values.
    y_pred:     Model predictions.
    split:      Dataset split label (``"test"`` / ``"train"``).
    model_name: Optional model display name (stored in the result).

    Returns
    -------
    EvaluationMetrics
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))

    # MAPE: skip zero-valued targets
    nonzero_mask = y_true != 0
    if nonzero_mask.sum() > 0:
        mape = float(
            np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask])
                           / y_true[nonzero_mask])) * 100
        )
    else:
        mape = None

    return EvaluationMetrics(
        rmse=rmse,
        mae=mae,
        mape=mape,
        r2=r2,
        n_samples=len(y_true),
        split=split,
        model_name=model_name,
    )
