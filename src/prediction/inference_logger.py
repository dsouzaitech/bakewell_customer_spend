"""
src.prediction.inference_logger
================================
MLflow inference metadata logger -- Phase 8.

``InferenceLogger``
    Logs one MLflow run per inference batch to the ``bakewell-inference``
    experiment (separate from training and evaluation experiments).

    Logged per run:
        params:
            model_name, model_version, algorithm, stage,
            prediction_year, prediction_month, batch_size, horizon_days
        metrics:
            inference_duration_s, batch_size (float), mean_predicted_spend,
            total_predicted_spend, p90_predicted_spend
        tags:
            mlflow.runName, mlflow_run_id (source training run),
            training_run_id, inference_run_id, prediction_timestamp,
            n_customers, phase=inference

The inference experiment is lightweight -- no artifacts are logged here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.mlflow.mlflow_manager import MLflowConfig, MLflowManager
from src.utils.logging import get_logger

if TYPE_CHECKING:
    from src.prediction.pipeline import PredictionResult

logger = get_logger(__name__)

_INFERENCE_EXPERIMENT = "bakewell-inference"


class InferenceLogger:
    """
    Logs inference metadata to a dedicated MLflow experiment.

    Parameters
    ----------
    manager:
        Configured :class:`~src.mlflow.mlflow_manager.MLflowManager`.
        The logger creates a separate manager pointed at the inference
        experiment so training runs are not polluted.
    """

    def __init__(self, manager: MLflowManager) -> None:
        # Build a separate config pointing at the inference experiment
        cfg = MLflowConfig(
            tracking_uri=manager.config.tracking_uri,
            artifact_location=manager.config.artifact_location,
            experiment_name=_INFERENCE_EXPERIMENT,
            registered_model_name=manager.config.registered_model_name,
            backend_store_uri=manager.config.backend_store_uri,
            enabled=manager.config.enabled,
        )
        self._manager = MLflowManager(cfg)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def log(self, result: "PredictionResult") -> str | None:
        """
        Open an MLflow run and log inference metadata from ``result``.

        Parameters
        ----------
        result:
            :class:`~src.prediction.pipeline.PredictionResult` to log.

        Returns
        -------
        MLflow run ID (str) or None if MLflow is disabled.
        """
        if not self._manager.is_enabled():
            return None

        self._manager.initialize()

        import mlflow
        from datetime import datetime

        preds = result.predictions
        run_name = f"inference_{result.inference_run_id}"

        try:
            with mlflow.start_run(
                run_name=run_name,
                tags={
                    "phase":                 "inference",
                    "model_name":            result.model_name,
                    "model_version":         str(result.model_version),
                    "algorithm":             result.algorithm,
                    "inference_run_id":      result.inference_run_id,
                    "prediction_timestamp":  datetime.now().isoformat(timespec="seconds"),
                    "training_run_id":       str(result.training_run_id or ""),
                    "source_mlflow_run_id":  result.mlflow_run_id,
                    "n_customers":           str(result.batch_size),
                },
            ) as active_run:
                mlflow.log_params({
                    "model_name":       result.model_name,
                    "model_version":    str(result.model_version),
                    "algorithm":        result.algorithm,
                    "stage":            "Production",
                    "prediction_year":  str(result.prediction_year),
                    "prediction_month": str(result.prediction_month),
                    "batch_size":       str(result.batch_size),
                })
                mlflow.log_metrics({
                    "inference_duration_s":    round(result.inference_duration_s, 4),
                    "batch_size":              float(result.batch_size),
                    "mean_predicted_spend":    float(np.mean(preds)),
                    "total_predicted_spend":   float(np.sum(preds)),
                    "p90_predicted_spend":     float(np.percentile(preds, 90)),
                    "min_predicted_spend":     float(np.min(preds)),
                    "max_predicted_spend":     float(np.max(preds)),
                })

                run_id = active_run.info.run_id

            logger.info(
                "[InferenceLogger] Logged inference run -> {id} "
                "(exp={exp}, batch_size={n})",
                id=run_id,
                exp=_INFERENCE_EXPERIMENT,
                n=result.batch_size,
            )
            return run_id

        except Exception as exc:
            logger.warning("[InferenceLogger] MLflow logging failed: {e}", e=exc)
            return None
