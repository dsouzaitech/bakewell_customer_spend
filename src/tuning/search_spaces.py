"""
src.tuning.search_spaces
=========================
Optuna search space definitions for Phase 6 HPO.

Each ``suggest_*`` function accepts an ``optuna.Trial`` and returns a dict
of hyperparameters **plus** a fully configured estimator.

Supported models:
    random_forest  ->  RandomForestRegressor
    xgboost        ->  XGBRegressor
    lightgbm       ->  LGBMRegressor
    catboost       ->  CatBoostRegressor

Usage::

    import optuna
    from src.tuning.search_spaces import build_estimator

    def objective(trial):
        model_name = "xgboost"
        params, estimator = build_estimator(trial, model_name)
        # train estimator, return cv_rmse
        ...
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

RANDOM_STATE: int = 42
N_JOBS: int = -1


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def build_estimator(trial: Any, model_name: str) -> tuple[dict[str, Any], Any]:
    """
    Sample hyperparameters for ``model_name`` from the Optuna trial space
    and return (params_dict, fitted_estimator_skeleton).

    Parameters
    ----------
    trial:
        ``optuna.Trial`` object (or a frozen dict for unit tests).
    model_name:
        One of: ``"random_forest"``, ``"xgboost"``, ``"lightgbm"``,
        ``"catboost"``.

    Returns
    -------
    tuple[dict, estimator]
        ``params`` — the sampled hyperparameter dict
        ``estimator`` — a configured (not yet fitted) estimator
    """
    _builders = {
        "random_forest": _build_random_forest,
        "xgboost": _build_xgboost,
        "lightgbm": _build_lightgbm,
        "catboost": _build_catboost,
    }
    if model_name not in _builders:
        raise ValueError(
            f"Unknown model_name={model_name!r}. "
            f"Choose from: {list(_builders)}"
        )
    return _builders[model_name](trial)


# ---------------------------------------------------------------------------
# Algorithm-specific search spaces
# ---------------------------------------------------------------------------


def _build_random_forest(trial: Any) -> tuple[dict[str, Any], Any]:
    from sklearn.ensemble import RandomForestRegressor

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=50),
        "max_depth": trial.suggest_int("max_depth", 4, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.7]),
        "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
    }
    estimator = RandomForestRegressor(
        **params,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )
    return params, estimator


def _build_xgboost(trial: Any) -> tuple[dict[str, Any], Any]:
    from xgboost import XGBRegressor

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 2000, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }
    estimator = XGBRegressor(
        **params,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbosity=0,
        early_stopping_rounds=50,
    )
    return params, estimator


def _build_lightgbm(trial: Any) -> tuple[dict[str, Any], Any]:
    from lightgbm import LGBMRegressor

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 2000, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 20, 300),
        "max_depth": trial.suggest_int("max_depth", -1, 20),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample": trial.suggest_float("subsample", 0.4, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }
    estimator = LGBMRegressor(
        **params,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbose=-1,
    )
    return params, estimator


def _build_catboost(trial: Any) -> tuple[dict[str, Any], Any]:
    from catboost import CatBoostRegressor

    params = {
        "iterations": trial.suggest_int("iterations", 200, 2000, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        "border_count": trial.suggest_int("border_count", 32, 255),
    }
    estimator = CatBoostRegressor(
        **params,
        random_state=RANDOM_STATE,
        verbose=0,
        early_stopping_rounds=50,
    )
    return params, estimator


# ---------------------------------------------------------------------------
# Mapping: model_name -> MLflow algorithm tag + early_stopping flag
# ---------------------------------------------------------------------------

@dataclass
class ModelMeta:
    display_name: str
    algorithm: str     # stored in MLflow tags + MySQL
    early_stopping: bool


MODEL_META: dict[str, ModelMeta] = {
    "random_forest": ModelMeta("RandomForest (Tuned)", "random_forest", False),
    "xgboost":       ModelMeta("XGBoost (Tuned)",      "xgboost",       True),
    "lightgbm":      ModelMeta("LightGBM (Tuned)",     "lightgbm",      True),
    "catboost":      ModelMeta("CatBoost (Tuned)",     "catboost",      True),
}

ALL_TUNABLE_MODELS: list[str] = list(MODEL_META)
