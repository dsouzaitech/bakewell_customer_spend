"""
src.training.metrics
=====================
MySQL persistence layer for training results.

``MetricsStore``
    Handles two concerns:

    1. MySQL -- INSERTs one row into ``training_metrics`` per model run,
       matching the schema defined in ``database/schema.sql``.

    2. Model serialisation -- delegates to
       :mod:`src.training.persistence` (``save_model`` / ``load_model``)
       so that Phase 6 can replace joblib serialisation with MLflow artifact
       logging without touching this class.

Run ID
------
Each training session produces a single ``session_id`` (ISO-8601 timestamp to
the second, e.g. ``"20240615T143201"``).  All 10 models in one session share
the same session timestamp prefix but differ by model name:
    ``"20240615T143201_LinearRegression"``

This satisfies the ``UNIQUE (run_id)`` constraint while making runs
auditable in chronological order.

CV statistics
-------------
``training_metrics`` has no dedicated CV-stats columns.  CV RMSE/MAE/R2
mean + std are stored as a JSON blob in the ``notes`` field so they are
preserved without schema changes.

MLflow readiness
----------------
``save()`` returns a dict with ``run_id``, ``artefact_path``, and
``rows_inserted``.  Phase 6 wraps this call inside an
:class:`~src.mlflow.experiment_tracker.ExperimentTracker` context and
additionally logs the artefact to MLflow.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, text

from src.training.persistence import load_model as _load_model
from src.training.persistence import model_path, save_model
from src.training.trainer import ModelResult
from src.utils.logging import get_logger

logger = get_logger(__name__)

_INSERT_SQL = """
INSERT INTO training_metrics (
    run_id,
    model_name,
    model_version,
    algorithm,
    task_type,
    n_train_samples,
    n_val_samples,
    n_features,
    rmse_train,
    rmse_val,
    mae_train,
    mae_val,
    r2_train,
    r2_val,
    hyperparameters,
    artefact_path,
    training_duration_s,
    notes
) VALUES (
    :run_id,
    :model_name,
    :model_version,
    :algorithm,
    :task_type,
    :n_train_samples,
    :n_val_samples,
    :n_features,
    :rmse_train,
    :rmse_val,
    :mae_train,
    :mae_val,
    :r2_train,
    :r2_val,
    :hyperparameters,
    :artefact_path,
    :training_duration_s,
    :notes
)
"""


class MetricsStore:
    """
    Persists :class:`~src.training.trainer.ModelResult` to MySQL and ``models/``.

    Parameters
    ----------
    engine:
        SQLAlchemy engine connected to the Bakewell database.
    model_dir:
        Directory for joblib serialization.  Default ``"models"``.
    model_version:
        Semver string stored in ``training_metrics.model_version``.
        Default ``"0.1.0"``.
    session_id:
        ISO-8601 timestamp string shared by all models in one training run.
        Generated automatically if not provided.
    """

    def __init__(
        self,
        engine: Engine,
        model_dir: str | Path = "models",
        model_version: str = "0.1.0",
        session_id: str | None = None,
    ) -> None:
        self.engine = engine
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model_version = model_version
        self.session_id = session_id or datetime.now().strftime("%Y%m%dT%H%M%S")

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def save(self, result: ModelResult) -> dict[str, Any]:
        """
        Persist a single model result.

        1. Serialize the fitted estimator to ``models/`` via persistence.save_model.
        2. INSERT a row into ``training_metrics``.

        Parameters
        ----------
        result:
            Output of :class:`~src.training.trainer.CrossValidationTrainer.train`.

        Returns
        -------
        dict with keys: ``run_id``, ``artefact_path``, ``rows_inserted``.
        """
        run_id = f"{self.session_id}_{result.spec.name}"
        artefact_path = self._serialize_model(result, run_id)
        rows_inserted = self._insert_metrics(result, run_id, str(artefact_path))

        logger.info(
            "[MetricsStore] Saved: run_id={r}, model={m}, artefact={a}",
            r=run_id, m=result.spec.name, a=artefact_path,
        )
        return {
            "run_id": run_id,
            "artefact_path": str(artefact_path),
            "rows_inserted": rows_inserted,
        }

    def load_model(self, run_id: str) -> Any:
        """
        Deserialise a previously saved model by ``run_id``.

        Delegates to :func:`~src.training.persistence.load_model`.

        Parameters
        ----------
        run_id:
            Value stored in ``training_metrics.run_id``.
        """
        path = model_path(self.model_dir, run_id)
        return _load_model(path)

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _serialize_model(self, result: ModelResult, run_id: str) -> Path:
        """
        Save fitted estimator via :func:`~src.training.persistence.save_model`.

        Delegates all I/O to persistence.py so Phase 6 can replace this
        with MLflow artifact logging without touching MetricsStore.
        """
        path = model_path(self.model_dir, run_id)
        return save_model(result.model, path)

    def _insert_metrics(
        self, result: ModelResult, run_id: str, artefact_path: str
    ) -> int:
        """INSERT one row into training_metrics."""
        hyperparams = self._extract_hyperparams(result)
        cv_notes = json.dumps({
            "cv_rmse_mean": round(result.cv_rmse_mean, 6),
            "cv_rmse_std": round(result.cv_rmse_std, 6),
            "cv_mae_mean": round(result.cv_mae_mean, 6),
            "cv_mae_std": round(result.cv_mae_std, 6),
            "cv_r2_mean": round(result.cv_r2_mean, 6),
            "cv_r2_std": round(result.cv_r2_std, 6),
            "n_folds": result.n_folds,
            "best_iteration": result.best_iteration,
        })

        params: dict[str, Any] = {
            "run_id": run_id,
            "model_name": result.spec.name,
            "model_version": self.model_version,
            "algorithm": result.spec.algorithm,
            "task_type": "regression",
            "n_train_samples": result.n_train,
            "n_val_samples": result.n_test,
            "n_features": result.n_features,
            "rmse_train": round(result.train_rmse, 6),
            "rmse_val": round(result.test_rmse, 6),
            "mae_train": round(result.train_mae, 6),
            "mae_val": round(result.test_mae, 6),
            "r2_train": round(result.train_r2, 6),
            "r2_val": round(result.test_r2, 6),
            "hyperparameters": json.dumps(hyperparams),
            "artefact_path": artefact_path,
            "training_duration_s": round(result.training_time_s, 2),
            "notes": cv_notes,
        }

        with self.engine.begin() as conn:
            conn.execute(text(_INSERT_SQL), params)

        return 1

    def _extract_hyperparams(self, result: ModelResult) -> dict[str, Any]:
        """Extract estimator hyperparameters as a JSON-serialisable dict."""
        try:
            params = result.model.get_params()
            clean: dict[str, Any] = {}
            for k, v in params.items():
                try:
                    json.dumps(v)
                    clean[k] = v
                except (TypeError, ValueError):
                    clean[k] = str(v)
            return clean
        except Exception:
            return {}
