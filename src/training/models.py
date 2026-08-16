"""
src.training.models
====================
Model registry for the Bakewell regression pipeline.

All 10 estimators are pre-configured with:
- A fixed ``RANDOM_STATE`` for reproducibility.
- Sensible default hyperparameters (not production-tuned — use Optuna for HPO).
- Early-stopping metadata so the trainer knows which fit params to inject.

``ModelSpec``
    Lightweight descriptor containing the estimator instance, display name,
    algorithm tag (stored in ``training_metrics.algorithm``), and whether the
    model supports early stopping via its ``fit()`` call.

``ModelRegistry``
    Returns the full list or a filtered subset of :class:`ModelSpec` objects.

Early stopping strategy
-----------------------
* **GradientBoostingRegressor** — uses ``n_iter_no_change`` + ``validation_fraction``
  (sklearn ≥ 0.20). No separate ``eval_set`` required.
* **XGBRegressor** — requires ``eval_set`` and ``early_stopping_rounds`` in
  ``fit()``. The trainer injects these per-fold.
* **LGBMRegressor** — requires ``callbacks=[early_stopping(...), log_evaluation(-1)]``
  in ``fit()``. The trainer injects these per-fold.
* **CatBoostRegressor** — requires ``eval_set`` in ``fit()``, controlled by
  ``early_stopping_rounds`` constructor param.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from xgboost import XGBRegressor

RANDOM_STATE: int = 42
N_JOBS: int = -1


@dataclass
class ModelSpec:
    """
    Descriptor for a single estimator.

    Attributes
    ----------
    name:           Human-readable model name (stored in training_metrics).
    algorithm:      Short algorithm tag (``training_metrics.algorithm``).
    estimator:      Configured sklearn-compatible estimator instance.
    early_stopping: Whether this model uses fit-time early stopping.
    fit_params:     Extra kwargs passed to ``estimator.fit()``.
                    For early-stopping models the trainer will inject
                    ``eval_set`` / ``callbacks`` dynamically; static params
                    (e.g. ``verbose=False``) go here.
    """

    name: str
    algorithm: str
    estimator: Any
    early_stopping: bool = False
    fit_params: dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    """Returns configured :class:`ModelSpec` objects for training."""

    _SPECS: list[ModelSpec] = [
        # ── Linear models ──────────────────────────────────────────────────────
        ModelSpec(
            name="LinearRegression",
            algorithm="linear_regression",
            estimator=LinearRegression(
                fit_intercept=True,
                n_jobs=N_JOBS,
            ),
            early_stopping=False,
        ),
        ModelSpec(
            name="Ridge",
            algorithm="ridge",
            estimator=Ridge(
                alpha=1.0,
                fit_intercept=True,
                max_iter=10_000,
                random_state=RANDOM_STATE,
            ),
            early_stopping=False,
        ),
        ModelSpec(
            name="Lasso",
            algorithm="lasso",
            estimator=Lasso(
                alpha=0.01,
                fit_intercept=True,
                max_iter=10_000,
                random_state=RANDOM_STATE,
            ),
            early_stopping=False,
        ),
        ModelSpec(
            name="ElasticNet",
            algorithm="elastic_net",
            estimator=ElasticNet(
                alpha=0.01,
                l1_ratio=0.5,
                fit_intercept=True,
                max_iter=10_000,
                random_state=RANDOM_STATE,
            ),
            early_stopping=False,
        ),
        # ── Ensemble — Bagging ─────────────────────────────────────────────────
        ModelSpec(
            name="RandomForest",
            algorithm="random_forest",
            estimator=RandomForestRegressor(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=5,
                max_features="sqrt",
                n_jobs=N_JOBS,
                random_state=RANDOM_STATE,
            ),
            early_stopping=False,
        ),
        ModelSpec(
            name="ExtraTrees",
            algorithm="extra_trees",
            estimator=ExtraTreesRegressor(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=5,
                max_features="sqrt",
                n_jobs=N_JOBS,
                random_state=RANDOM_STATE,
            ),
            early_stopping=False,
        ),
        # ── Ensemble — Gradient Boosting ───────────────────────────────────────
        ModelSpec(
            name="GradientBoosting",
            algorithm="gradient_boosting",
            estimator=GradientBoostingRegressor(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=5,
                min_samples_leaf=5,
                subsample=0.8,
                validation_fraction=0.15,
                n_iter_no_change=30,   # built-in early stopping
                tol=1e-4,
                random_state=RANDOM_STATE,
            ),
            early_stopping=False,  # handled internally by sklearn
        ),
        ModelSpec(
            name="XGBoost",
            algorithm="xgboost",
            estimator=XGBRegressor(
                n_estimators=1000,
                learning_rate=0.05,
                max_depth=6,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.8,
                gamma=0.1,
                reg_alpha=0.01,
                reg_lambda=1.0,
                tree_method="hist",
                n_jobs=N_JOBS,
                random_state=RANDOM_STATE,
                eval_metric="rmse",
                early_stopping_rounds=50,
                verbosity=0,
            ),
            early_stopping=True,
            fit_params={"verbose": False},
        ),
        ModelSpec(
            name="LightGBM",
            algorithm="lightgbm",
            estimator=LGBMRegressor(
                n_estimators=1000,
                learning_rate=0.05,
                num_leaves=63,
                max_depth=-1,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.01,
                reg_lambda=1.0,
                n_jobs=N_JOBS,
                random_state=RANDOM_STATE,
            ),
            early_stopping=True,
            fit_params={},
        ),
        ModelSpec(
            name="CatBoost",
            algorithm="catboost",
            estimator=CatBoostRegressor(
                iterations=1000,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=3.0,
                border_count=128,
                early_stopping_rounds=50,
                eval_metric="RMSE",
                random_seed=RANDOM_STATE,
                verbose=False,
                allow_writing_files=False,
            ),
            early_stopping=True,
            fit_params={},
        ),
    ]

    @classmethod
    def all(cls) -> list[ModelSpec]:
        """Return all 10 model specs."""
        return cls._SPECS

    @classmethod
    def get(cls, name: str) -> ModelSpec:
        """Return a single model spec by name (case-insensitive)."""
        for spec in cls._SPECS:
            if spec.name.lower() == name.lower():
                return spec
        available = [s.name for s in cls._SPECS]
        raise KeyError(f"Model '{name}' not found. Available: {available}")

    @classmethod
    def names(cls) -> list[str]:
        """Return all model names."""
        return [s.name for s in cls._SPECS]

    @classmethod
    def filter(cls, names: list[str]) -> list[ModelSpec]:
        """Return specs for the requested model names."""
        return [cls.get(n) for n in names]
