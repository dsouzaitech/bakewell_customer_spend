"""
src.training.trainer
=====================
Cross-validation trainer for all Bakewell regression models.

Phase 6 addition: ``train()`` accepts an optional ``optuna_trial`` parameter.
When provided, each fold's validation RMSE is reported to the Optuna pruner
via ``trial.report(fold_rmse, step=fold_idx)``.  If ``trial.should_prune()``
returns True the fold loop raises ``optuna.exceptions.TrialPruned``.

``CrossValidationTrainer``
    Performs K-Fold CV, computes RMSE/MAE/R2 per fold, handles early stopping
    injection for XGBoost, LightGBM and CatBoost, and returns a
    :class:`ModelResult` with fold-level statistics and the final model fitted
    on the full training set.

Final model evaluation delegates to :func:`src.training.evaluator.evaluate`
so Phase 6 MLflow metric logging wraps those calls without touching the loop.
"""

from __future__ import annotations

import time
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from src.training.evaluator import evaluate as _evaluate
from src.training.models import ModelSpec
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FoldResult:
    """Metrics for a single CV fold."""

    fold: int
    rmse_train: float
    rmse_val: float
    mae_train: float
    mae_val: float
    r2_train: float
    r2_val: float
    best_iteration: int | None = None


@dataclass
class ModelResult:
    """
    Complete training result for a single model.

    The ``model`` attribute is the estimator re-fitted on the full training
    set after CV is complete.
    """

    spec: ModelSpec
    model: Any
    cv_rmse_mean: float
    cv_rmse_std: float
    cv_mae_mean: float
    cv_mae_std: float
    cv_r2_mean: float
    cv_r2_std: float
    train_rmse: float
    train_mae: float
    train_r2: float
    test_rmse: float
    test_mae: float
    test_r2: float
    n_train: int
    n_test: int
    n_features: int
    n_folds: int
    fold_results: list[FoldResult] = field(default_factory=list)
    training_time_s: float = 0.0
    best_iteration: int | None = None

    def summary(self) -> str:
        return (
            f"{self.spec.name:25s} | "
            f"CV RMSE {self.cv_rmse_mean:.4f} +-{self.cv_rmse_std:.4f} | "
            f"Test RMSE {self.test_rmse:.4f} | "
            f"R2 {self.test_r2:.4f} | "
            f"{self.training_time_s:.1f}s"
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Return (RMSE, MAE, R2) -- used inside the CV fold loop."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return rmse, mae, r2


def _inject_early_stopping_params(
    spec: ModelSpec,
    X_sub_train: np.ndarray,
    y_sub_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
) -> dict[str, Any]:
    """Build fit-time kwargs for early-stopping models."""
    algo = spec.algorithm
    extra: dict[str, Any] = dict(spec.fit_params)

    if algo == "xgboost":
        extra["eval_set"] = [(X_eval, y_eval)]
        extra["verbose"] = False

    elif algo == "lightgbm":
        from lightgbm import early_stopping as lgb_early_stopping, log_evaluation
        extra["eval_set"] = [(X_eval, y_eval)]
        extra["callbacks"] = [
            lgb_early_stopping(stopping_rounds=50, verbose=False),
            log_evaluation(period=-1),
        ]

    elif algo == "catboost":
        extra["eval_set"] = (X_eval, y_eval)

    return extra


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class CrossValidationTrainer:
    """
    Trains a single model spec with K-Fold CV and returns a :class:`ModelResult`.

    Parameters
    ----------
    n_folds:
        Number of CV folds.  Default 5.
    shuffle:
        Whether to shuffle the data before splitting.  Default True.
    random_state:
        Seed for fold splits.  Default 42.
    early_stop_eval_fraction:
        Fraction of each fold's training portion reserved for early stopping.
        Only used for models with ``early_stopping=True``.  Default 0.15.
    """

    def __init__(
        self,
        n_folds: int = 5,
        shuffle: bool = True,
        random_state: int = 42,
        early_stop_eval_fraction: float = 0.15,
    ) -> None:
        self.n_folds = n_folds
        self.shuffle = shuffle
        self.random_state = random_state
        self.early_stop_eval_fraction = early_stop_eval_fraction

    def train(
        self,
        spec: ModelSpec,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        optuna_trial: Any | None = None,
    ) -> ModelResult:
        """
        Run K-Fold CV then re-fit on the full training set.

        Parameters
        ----------
        spec:           Model descriptor.
        X_train:        Training features.
        y_train:        Training target.
        X_test:         Test features (never seen during CV).
        y_test:         Test target.
        optuna_trial:   Optional ``optuna.Trial``.  When provided, each fold's
                        validation RMSE is reported to the Optuna pruner.
                        If ``trial.should_prune()`` returns True,
                        ``optuna.exceptions.TrialPruned`` is raised.

        Returns
        -------
        ModelResult
        """
        logger.info("[Trainer] Starting CV for {m} ({f} folds)", m=spec.name, f=self.n_folds)
        t_start = time.perf_counter()

        X_tr = X_train.values if hasattr(X_train, "values") else np.array(X_train)
        y_tr = y_train.values if hasattr(y_train, "values") else np.array(y_train)
        X_te = X_test.values if hasattr(X_test, "values") else np.array(X_test)
        y_te = y_test.values if hasattr(y_test, "values") else np.array(y_test)

        kf = KFold(n_splits=self.n_folds, shuffle=self.shuffle, random_state=self.random_state)
        fold_results: list[FoldResult] = []

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_tr), start=1):
            X_fold_train = X_tr[train_idx]
            y_fold_train = y_tr[train_idx]
            X_fold_val = X_tr[val_idx]
            y_fold_val = y_tr[val_idx]

            estimator = deepcopy(spec.estimator)

            if spec.early_stopping:
                n_eval = max(1, int(len(X_fold_train) * self.early_stop_eval_fraction))
                X_sub = X_fold_train[:-n_eval]
                y_sub = y_fold_train[:-n_eval]
                X_ev = X_fold_train[-n_eval:]
                y_ev = y_fold_train[-n_eval:]
                fit_kwargs = _inject_early_stopping_params(spec, X_sub, y_sub, X_ev, y_ev)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    estimator.fit(X_sub, y_sub, **fit_kwargs)
            else:
                estimator.fit(X_fold_train, y_fold_train, **dict(spec.fit_params))

            y_train_pred = estimator.predict(X_fold_train)
            y_val_pred = estimator.predict(X_fold_val)

            rmse_tr, mae_tr, r2_tr = _compute_metrics(y_fold_train, y_train_pred)
            rmse_val, mae_val, r2_val = _compute_metrics(y_fold_val, y_val_pred)

            best_iter: int | None = None
            if hasattr(estimator, "best_iteration_"):
                best_iter = int(estimator.best_iteration_)
            elif hasattr(estimator, "best_iteration"):
                best_iter = int(estimator.best_iteration)

            fold_results.append(
                FoldResult(
                    fold=fold_idx,
                    rmse_train=rmse_tr,
                    rmse_val=rmse_val,
                    mae_train=mae_tr,
                    mae_val=mae_val,
                    r2_train=r2_tr,
                    r2_val=r2_val,
                    best_iteration=best_iter,
                )
            )
            logger.debug(
                "[Trainer] Fold {f}/{n} -- RMSE train={rt:.4f} val={rv:.4f}",
                f=fold_idx, n=self.n_folds, rt=rmse_tr, rv=rmse_val,
            )

            # Optuna pruning: report intermediate value after each fold
            if optuna_trial is not None:
                optuna_trial.report(rmse_val, step=fold_idx)
                if optuna_trial.should_prune():
                    import optuna
                    logger.debug(
                        "[Trainer] Trial pruned at fold {f} (RMSE={r:.4f})",
                        f=fold_idx, r=rmse_val,
                    )
                    raise optuna.exceptions.TrialPruned()

        # Aggregate CV metrics
        rmse_vals = [fr.rmse_val for fr in fold_results]
        mae_vals = [fr.mae_val for fr in fold_results]
        r2_vals = [fr.r2_val for fr in fold_results]

        cv_rmse_mean = float(np.mean(rmse_vals))
        cv_rmse_std = float(np.std(rmse_vals))
        cv_mae_mean = float(np.mean(mae_vals))
        cv_mae_std = float(np.std(mae_vals))
        cv_r2_mean = float(np.mean(r2_vals))
        cv_r2_std = float(np.std(r2_vals))

        logger.info(
            "[Trainer] {m} CV done -- RMSE {rmse:.4f} +-{std:.4f}",
            m=spec.name, rmse=cv_rmse_mean, std=cv_rmse_std,
        )

        # Final model: re-fit on full training set
        final_estimator = deepcopy(spec.estimator)
        if spec.early_stopping:
            n_eval = max(1, int(len(X_tr) * self.early_stop_eval_fraction))
            X_sub = X_tr[:-n_eval]
            y_sub = y_tr[:-n_eval]
            X_ev = X_tr[-n_eval:]
            y_ev = y_tr[-n_eval:]
            final_fit_kwargs = _inject_early_stopping_params(spec, X_sub, y_sub, X_ev, y_ev)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                final_estimator.fit(X_sub, y_sub, **final_fit_kwargs)
        else:
            final_estimator.fit(X_tr, y_tr, **dict(spec.fit_params))

        # Delegate final eval to evaluator.evaluate() for MLflow hook point
        train_eval = _evaluate(final_estimator, X_tr, y_tr, split="train")
        test_eval = _evaluate(final_estimator, X_te, y_te, split="test")
        train_rmse, train_mae, train_r2 = train_eval.rmse, train_eval.mae, train_eval.r2
        test_rmse, test_mae, test_r2 = test_eval.rmse, test_eval.mae, test_eval.r2

        best_iter_final: int | None = None
        if hasattr(final_estimator, "best_iteration_"):
            best_iter_final = int(final_estimator.best_iteration_)
        elif hasattr(final_estimator, "best_iteration"):
            best_iter_final = int(final_estimator.best_iteration)

        training_time = time.perf_counter() - t_start

        result = ModelResult(
            spec=spec,
            model=final_estimator,
            cv_rmse_mean=cv_rmse_mean,
            cv_rmse_std=cv_rmse_std,
            cv_mae_mean=cv_mae_mean,
            cv_mae_std=cv_mae_std,
            cv_r2_mean=cv_r2_mean,
            cv_r2_std=cv_r2_std,
            train_rmse=train_rmse,
            train_mae=train_mae,
            train_r2=train_r2,
            test_rmse=test_rmse,
            test_mae=test_mae,
            test_r2=test_r2,
            n_train=len(X_tr),
            n_test=len(X_te),
            n_features=X_tr.shape[1],
            n_folds=self.n_folds,
            fold_results=fold_results,
            training_time_s=training_time,
            best_iteration=best_iter_final,
        )
        logger.info("[Trainer] %s", result.summary())
        return result
