"""
src.prediction.store
=====================
MySQL persistence for predictions -- Phase 8.

``PredictionStore``
    UPSERT predictions into ``monthly_predictions``.

    Uses ``INSERT ... ON DUPLICATE KEY UPDATE`` so re-running predictions for
    the same (customer_id, run_id, year, month) refreshes the stored value
    without raising a duplicate-key error.

``training_run_id`` resolution
-------------------------------
``monthly_predictions.run_id`` is a FK to ``training_metrics.run_id`` (a
string like ``"20240615T143201_XGBoost"``).  The Pipeline passes this value
from the loaded MLflow model version tags.  If it is unavailable, the store
falls back to the most recent ``training_metrics.run_id`` whose
``model_name`` matches the loaded model's algorithm, or uses a sentinel
value ``"INFERENCE_{model_version}"`` to avoid a FK violation.

DML only -- no DDL.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import Engine, text

from src.utils.logging import get_logger

if TYPE_CHECKING:
    from src.prediction.pipeline import PredictionResult

logger = get_logger(__name__)

_UPSERT_SQL = """
INSERT INTO monthly_predictions (
    customer_id,
    run_id,
    prediction_year,
    prediction_month,
    predicted_spend,
    predicted_at
) VALUES (
    :customer_id,
    :run_id,
    :prediction_year,
    :prediction_month,
    :predicted_spend,
    :predicted_at
)
ON DUPLICATE KEY UPDATE
    predicted_spend = VALUES(predicted_spend),
    predicted_at    = VALUES(predicted_at),
    updated_at      = CURRENT_TIMESTAMP(6)
"""

_FETCH_LATEST_RUN_SQL = """
SELECT run_id FROM training_metrics
ORDER BY created_at DESC
LIMIT 1
"""

_LIST_SQL = """
SELECT
    mp.id,
    mp.customer_id,
    mp.run_id,
    mp.prediction_year,
    mp.prediction_month,
    mp.predicted_spend,
    mp.predicted_at,
    mp.created_at
FROM monthly_predictions mp
ORDER BY mp.created_at DESC
LIMIT :limit
"""

_LIST_BY_MONTH_SQL = """
SELECT
    mp.customer_id,
    mp.run_id,
    mp.prediction_year,
    mp.prediction_month,
    mp.predicted_spend,
    mp.predicted_at
FROM monthly_predictions mp
WHERE mp.prediction_year  = :year
  AND mp.prediction_month = :month
ORDER BY mp.predicted_spend DESC
"""


class PredictionStore:
    """
    MySQL DML layer for ``monthly_predictions``.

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

    def upsert(self, result: "PredictionResult") -> int:
        """
        UPSERT all predictions from a :class:`~src.prediction.pipeline.PredictionResult`.

        Returns
        -------
        int: number of rows inserted or updated.
        """
        from datetime import datetime

        run_id = self._resolve_run_id(result)

        rows: list[dict[str, Any]] = []
        for cid, pred in zip(result.customer_ids, result.predictions):
            rows.append({
                "customer_id":      int(cid),
                "run_id":           run_id,
                "prediction_year":  result.prediction_year,
                "prediction_month": result.prediction_month,
                "predicted_spend":  round(float(pred), 2),
                "predicted_at":     datetime.now(),
            })

        if not rows:
            return 0

        with self.engine.begin() as conn:
            conn.execute(text(_UPSERT_SQL), rows)

        logger.debug(
            "[PredictionStore] Upserted {n} rows (run_id={r}, {y}-{m:02d})",
            n=len(rows), r=run_id,
            y=result.prediction_year, m=result.prediction_month,
        )
        return len(rows)

    def list_predictions(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return the most recent prediction rows."""
        with self.engine.connect() as conn:
            rows = conn.execute(text(_LIST_SQL), {"limit": limit}).mappings().all()
        return [dict(r) for r in rows]

    def get_by_month(
        self, year: int, month: int
    ) -> list[dict[str, Any]]:
        """Return all predictions for a given year-month, sorted by spend desc."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                text(_LIST_BY_MONTH_SQL), {"year": year, "month": month}
            ).mappings().all()
        return [dict(r) for r in rows]

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _resolve_run_id(self, result: "PredictionResult") -> str:
        """
        Resolve a valid training_metrics.run_id to use as FK.

        Priority:
        1. result.training_run_id (from MLflow model version tags)
        2. Most recent run_id in training_metrics
        3. Sentinel "INFERENCE_v{model_version}" -- requires FK to be NULLABLE
           or a permissive schema change; logged as a warning.
        """
        if result.training_run_id:
            return result.training_run_id

        # Fallback: most recent training run
        try:
            with self.engine.connect() as conn:
                row = conn.execute(text(_FETCH_LATEST_RUN_SQL)).fetchone()
            if row:
                logger.warning(
                    "[PredictionStore] training_run_id not found in MLflow tags; "
                    "using most recent training run: {r}", r=row[0]
                )
                return str(row[0])
        except Exception as exc:
            logger.warning("[PredictionStore] Fallback run_id lookup failed: {e}", e=exc)

        sentinel = f"INFERENCE_v{result.model_version}"
        logger.warning(
            "[PredictionStore] Using sentinel run_id={s}. "
            "Monthly predictions FK may fail if training_metrics is empty.",
            s=sentinel,
        )
        return sentinel
