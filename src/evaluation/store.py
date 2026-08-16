"""
src.evaluation.store
=====================
MySQL persistence layer for Phase 7 evaluation results.

``EvaluationStore``
    Inserts one row per (model, split) pair per evaluation session into
    ``model_evaluations`` (Phase 7 schema).

    Provides:
        save(run_id, model_name, algorithm, metrics, ...)
        list_evaluations(limit)
        get_best(split, metric)
        get_by_eval_run(eval_run_id)

DML only -- no DDL.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import Engine, text

from src.evaluation.metrics import EvaluationMetrics
from src.utils.logging import get_logger

logger = get_logger(__name__)

_INSERT_SQL = """
INSERT INTO model_evaluations (
    eval_run_id,
    training_run_id,
    model_name,
    algorithm,
    split,
    rmse,
    mae,
    mape,
    r2,
    n_samples,
    dataset_version,
    mlflow_run_id,
    mlflow_experiment_id,
    notes
) VALUES (
    :eval_run_id,
    :training_run_id,
    :model_name,
    :algorithm,
    :split,
    :rmse,
    :mae,
    :mape,
    :r2,
    :n_samples,
    :dataset_version,
    :mlflow_run_id,
    :mlflow_experiment_id,
    :notes
)
"""

_GET_BEST_SQL = """
SELECT *
FROM model_evaluations
WHERE split = :split
  AND rmse IS NOT NULL
ORDER BY rmse ASC
LIMIT 1
"""

_GET_BEST_BY_METRIC_SQL = """
SELECT *
FROM model_evaluations
WHERE split = :split
  AND {metric} IS NOT NULL
ORDER BY {metric} {order}
LIMIT 1
"""

_LIST_SQL = """
SELECT *
FROM model_evaluations
ORDER BY created_at DESC
LIMIT :limit
"""

_GET_BY_EVAL_RUN_SQL = """
SELECT *
FROM model_evaluations
WHERE eval_run_id = :eval_run_id
ORDER BY rmse ASC
"""


class EvaluationStore:
    """
    MySQL repository for model evaluation results.

    Parameters
    ----------
    engine:
        SQLAlchemy engine connected to the Bakewell database.
    """

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def save(
        self,
        eval_run_id: str,
        model_name: str,
        metrics: EvaluationMetrics,
        training_run_id: str | None = None,
        algorithm: str | None = None,
        dataset_version: str | None = None,
        mlflow_run_id: str | None = None,
        mlflow_experiment_id: str | None = None,
        notes: dict[str, Any] | None = None,
    ) -> int:
        """
        INSERT one evaluation row for a single model / split.

        Returns 1 (rows inserted).
        """
        flat = metrics.as_flat_dict()
        params: dict[str, Any] = {
            "eval_run_id":          eval_run_id,
            "training_run_id":      training_run_id,
            "model_name":           model_name,
            "algorithm":            algorithm,
            "split":                metrics.split,
            "rmse":                 flat.get("rmse"),
            "mae":                  flat.get("mae"),
            "mape":                 flat.get("mape"),
            "r2":                   flat.get("r2"),
            "n_samples":            flat.get("n_samples"),
            "dataset_version":      dataset_version,
            "mlflow_run_id":        mlflow_run_id,
            "mlflow_experiment_id": mlflow_experiment_id,
            "notes":                json.dumps(notes or {}),
        }
        with self.engine.begin() as conn:
            conn.execute(text(_INSERT_SQL), params)
        logger.info(
            "[EvalStore] Saved {m} [{s}] rmse={r}",
            m=model_name, s=metrics.split, r=flat.get("rmse"),
        )
        return 1

    def get_best(
        self,
        split: str = "test",
        metric: str = "rmse",
    ) -> dict[str, Any] | None:
        """
        Return the row with the best value for ``metric`` on ``split``.

        Lower-is-better for rmse/mae/mape; higher-is-better for r2.
        """
        order = "DESC" if metric == "r2" else "ASC"
        sql = _GET_BEST_BY_METRIC_SQL.format(metric=metric, order=order)
        with self.engine.connect() as conn:
            row = conn.execute(text(sql), {"split": split}).mappings().first()
        return dict(row) if row else None

    def list_evaluations(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return the most recent evaluation rows."""
        with self.engine.connect() as conn:
            rows = conn.execute(text(_LIST_SQL), {"limit": limit}).mappings().all()
        return [dict(r) for r in rows]

    def get_by_eval_run(self, eval_run_id: str) -> list[dict[str, Any]]:
        """Return all rows for a single evaluation session."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                text(_GET_BY_EVAL_RUN_SQL), {"eval_run_id": eval_run_id}
            ).mappings().all()
        return [dict(r) for r in rows]
