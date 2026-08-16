"""
src.training.evaluator
=======================
Stateless model evaluation utilities.

Separating evaluation from the trainer enables:
1. Reuse across training, prediction serving, and future monitoring pipelines.
2. Phase 6 MLflow metric logging to wrap :func:`evaluate` without touching
   :class:`~src.training.trainer.CrossValidationTrainer`.

``EvaluationResult``
    Dataclass carrying RMSE, MAE, R², residuals, and the predicted values for
    a single evaluation pass.

``CVMetrics``
    Aggregate statistics (mean + std) computed from a sequence of
    :class:`EvaluationResult` objects -- one per CV fold.

``ModelEvaluator``
    Thin class that orchestrates evaluation calls.  All computation is
    delegated to the module-level :func:`evaluate` function.

Functions
---------
evaluate(model, X, y) -> EvaluationResult
    Predict with ``model`` on ``X`` and compare against ``y``.
aggregate_folds(fold_evals) -> CVMetrics
    Compute mean/std across a list of per-fold EvaluationResults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Result dataclasses
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class EvaluationResult:
    """
    Metrics and predictions for a single model evaluation pass.

    Attributes
    ----------
    rmse:
        Root-mean-squared error.
    mae:
        Mean absolute error.
    r2:
        Coefficient of determination (R²).
    n_samples:
        Number of samples evaluated.
    y_true:
        Ground-truth target values.
    y_pred:
        Model predictions.
    residuals:
        ``y_true - y_pred``.
    split:
        Label for the evaluation split, e.g. ``"train"`` / ``"val"`` /
        ``"test"``.  Used for logging and MLflow metric naming in Phase 6.
    """

    rmse: float
    mae: float
    r2: float
    n_samples: int
    y_true: np.ndarray
    y_pred: np.ndarray
    residuals: np.ndarray
    split: str = "val"

    def as_dict(self) -> dict[str, float]:
        """Return ``{rmse, mae, r2}`` as a plain dict for logging/storage."""
        return {
            f"{self.split}_rmse": self.rmse,
            f"{self.split}_mae": self.mae,
            f"{self.split}_r2": self.r2,
        }


@dataclass
class CVMetrics:
    """
    Cross-validation aggregate statistics across multiple folds.

    Attributes
    ----------
    rmse_mean / rmse_std:
        Mean and standard deviation of RMSE across folds.
    mae_mean / mae_std:
        Mean and standard deviation of MAE across folds.
    r2_mean / r2_std:
        Mean and standard deviation of R² across folds.
    n_folds:
        Number of folds aggregated.
    fold_rmses / fold_maes / fold_r2s:
        Per-fold raw values (for distribution analysis).
    """

    rmse_mean: float
    rmse_std: float
    mae_mean: float
    mae_std: float
    r2_mean: float
    r2_std: float
    n_folds: int
    fold_rmses: list[float] = field(default_factory=list)
    fold_maes: list[float] = field(default_factory=list)
    fold_r2s: list[float] = field(default_factory=list)

    def as_dict(self) -> dict[str, float]:
        """Return the aggregate metrics as a flat dict."""
        return {
            "cv_rmse_mean": self.rmse_mean,
            "cv_rmse_std": self.rmse_std,
            "cv_mae_mean": self.mae_mean,
            "cv_mae_std": self.mae_std,
            "cv_r2_mean": self.r2_mean,
            "cv_r2_std": self.r2_std,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Module-level functions
# ──────────────────────────────────────────────────────────────────────────────


def evaluate(
    model: Any,
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series,
    split: str = "val",
) -> EvaluationResult:
    """
    Evaluate a fitted model on a labelled dataset.

    Parameters
    ----------
    model:
        Any fitted estimator that implements ``.predict(X)``.
    X:
        Feature matrix.
    y:
        Ground-truth target values.
    split:
        Label for this evaluation pass (``"train"``, ``"val"``, ``"test"``).

    Returns
    -------
    EvaluationResult
    """
    X_arr = X.values if hasattr(X, "values") else np.asarray(X)
    y_arr = y.values if hasattr(y, "values") else np.asarray(y)

    y_pred = model.predict(X_arr)

    rmse = float(np.sqrt(mean_squared_error(y_arr, y_pred)))
    mae = float(mean_absolute_error(y_arr, y_pred))
    r2 = float(r2_score(y_arr, y_pred))
    residuals = y_arr - y_pred

    logger.debug(
        "[evaluator] {s}: RMSE={r:.4f} MAE={m:.4f} R2={r2:.4f} n={n}",
        s=split, r=rmse, m=mae, r2=r2, n=len(y_arr),
    )
    return EvaluationResult(
        rmse=rmse,
        mae=mae,
        r2=r2,
        n_samples=len(y_arr),
        y_true=y_arr,
        y_pred=y_pred,
        residuals=residuals,
        split=split,
    )


def aggregate_folds(fold_evals: list[EvaluationResult]) -> CVMetrics:
    """
    Aggregate a list of per-fold :class:`EvaluationResult` objects into
    :class:`CVMetrics`.

    Parameters
    ----------
    fold_evals:
        One :class:`EvaluationResult` per CV fold (``split="val"``).

    Returns
    -------
    CVMetrics
    """
    if not fold_evals:
        raise ValueError("fold_evals must not be empty.")

    rmses = [ev.rmse for ev in fold_evals]
    maes = [ev.mae for ev in fold_evals]
    r2s = [ev.r2 for ev in fold_evals]

    return CVMetrics(
        rmse_mean=float(np.mean(rmses)),
        rmse_std=float(np.std(rmses)),
        mae_mean=float(np.mean(maes)),
        mae_std=float(np.std(maes)),
        r2_mean=float(np.mean(r2s)),
        r2_std=float(np.std(r2s)),
        n_folds=len(fold_evals),
        fold_rmses=rmses,
        fold_maes=maes,
        fold_r2s=r2s,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Class wrapper
# ──────────────────────────────────────────────────────────────────────────────


class ModelEvaluator:
    """
    Thin orchestration class for model evaluation.

    Wraps the module-level :func:`evaluate` and :func:`aggregate_folds`
    functions.  Phase 6 will extend this class to also log metrics to MLflow
    via :class:`~src.mlflow.experiment_tracker.ExperimentTracker`.

    Parameters
    ----------
    mlflow_tracker:
        Optional :class:`~src.mlflow.experiment_tracker.ExperimentTracker`.
        When provided in Phase 6, metrics are logged automatically.
        In Phase 5, this parameter is accepted but ignored.
    """

    def __init__(self, mlflow_tracker: Any | None = None) -> None:
        # Phase 5: tracker stored but not used.
        # Phase 6: self._tracker = mlflow_tracker (an ExperimentTracker)
        self._tracker = mlflow_tracker

    def evaluate(
        self,
        model: Any,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
        split: str = "val",
    ) -> EvaluationResult:
        """
        Evaluate and (Phase 6) log metrics.

        Parameters
        ----------
        model, X, y, split:
            Forwarded to :func:`evaluate`.

        Returns
        -------
        EvaluationResult
        """
        result = evaluate(model, X, y, split=split)
        # Phase 6: if self._tracker:
        #     self._tracker.log_metrics(result.as_dict())
        return result

    def aggregate(self, fold_evals: list[EvaluationResult]) -> CVMetrics:
        """Aggregate fold evaluations into :class:`CVMetrics`."""
        return aggregate_folds(fold_evals)
