"""
src.tuning.store
=================
MySQL persistence layer for hyperparameter tuning results.

``TuningStore``
    Inserts one row per completed Optuna study into ``tuning_results``
    (Phase 6 schema addition in ``database/schema.sql``).

    Provides:
        save(result)       -> INSERT best trial summary
        get_best(model)    -> SELECT row with lowest cv_rmse for a model
        list_studies()     -> SELECT all rows ordered by created_at DESC

DML only -- no DDL; schema lives in ``database/schema.sql``.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy import Engine, text

from src.utils.logging import get_logger

logger = get_logger(__name__)

_INSERT_SQL = """
INSERT INTO tuning_results (
    study_name,
    model_name,
    model_version,
    n_trials,
    best_trial_number,
    cv_rmse,
    cv_mae,
    cv_r2,
    hyperparameters,
    mlflow_run_id,
    mlflow_experiment_id,
    dataset_version,
    feature_count,
    training_duration_s,
    notes
) VALUES (
    :study_name,
    :model_name,
    :model_version,
    :n_trials,
    :best_trial_number,
    :cv_rmse,
    :cv_mae,
    :cv_r2,
    :hyperparameters,
    :mlflow_run_id,
    :mlflow_experiment_id,
    :dataset_version,
    :feature_count,
    :training_duration_s,
    :notes
)
"""

_GET_BEST_SQL = """
SELECT *
FROM tuning_results
WHERE model_name = :model_name
ORDER BY cv_rmse ASC
LIMIT 1
"""

_LIST_SQL = """
SELECT *
FROM tuning_results
ORDER BY created_at DESC
LIMIT :limit
"""


class TuningStore:
    """
    MySQL repository for tuning results.

    Parameters
    ----------
    engine:
        SQLAlchemy engine connected to the Bakewell database.
    model_version:
        Semver string for the model iteration.  Default ``"0.1.0"``.
    """

    def __init__(self, engine: Engine, model_version: str = "0.1.0") -> None:
        self.engine = engine
        self.model_version = model_version

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def save(self, result: "OptimizationSummary") -> int:
        """
        INSERT one row summarising the best trial of a completed study.

        Parameters
        ----------
        result:
            :class:`OptimizationSummary` produced by
            :class:`HyperparameterOptimizer`.

        Returns
        -------
        int: 1 (rows inserted)
        """
        notes = json.dumps({
            "n_pruned": result.n_pruned,
            "n_failed": result.n_failed,
            "sampler": result.sampler_name,
            "pruner": result.pruner_name,
        })
        params: dict[str, Any] = {
            "study_name": result.study_name,
            "model_name": result.model_name,
            "model_version": self.model_version,
            "n_trials": result.n_trials,
            "best_trial_number": result.best_trial_number,
            "cv_rmse": round(result.best_cv_rmse, 6),
            "cv_mae": round(result.best_cv_mae, 6) if result.best_cv_mae else None,
            "cv_r2": round(result.best_cv_r2, 6) if result.best_cv_r2 else None,
            "hyperparameters": json.dumps(result.best_params),
            "mlflow_run_id": result.mlflow_run_id,
            "mlflow_experiment_id": result.mlflow_experiment_id,
            "dataset_version": result.dataset_version,
            "feature_count": result.feature_count,
            "training_duration_s": round(result.total_duration_s, 2),
            "notes": notes,
        }
        with self.engine.begin() as conn:
            conn.execute(text(_INSERT_SQL), params)
        logger.info(
            "[TuningStore] Saved study={s} model={m} cv_rmse={r:.4f}",
            s=result.study_name, m=result.model_name, r=result.best_cv_rmse,
        )
        return 1

    def get_best(self, model_name: str) -> dict[str, Any] | None:
        """
        Return the row with the lowest cv_rmse for the given model.

        Parameters
        ----------
        model_name:
            E.g. ``"xgboost"`` or ``"random_forest"``.

        Returns
        -------
        dict or None
        """
        with self.engine.connect() as conn:
            row = conn.execute(
                text(_GET_BEST_SQL), {"model_name": model_name}
            ).mappings().first()
        if row is None:
            return None
        return dict(row)

    def list_studies(self, limit: int = 50) -> list[dict[str, Any]]:
        """
        Return the most recent tuning runs.

        Parameters
        ----------
        limit:
            Maximum rows to return.  Default 50.
        """
        with self.engine.connect() as conn:
            rows = conn.execute(
                text(_LIST_SQL), {"limit": limit}
            ).mappings().all()
        return [dict(r) for r in rows]
