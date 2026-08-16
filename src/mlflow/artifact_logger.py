"""
src.mlflow.artifact_logger
===========================
Artifact logging -- Phase 6 ACTIVATED.

Dispatches model logging to the correct MLflow flavour:
    xgboost   -> mlflow.xgboost.log_model
    lightgbm  -> mlflow.lightgbm.log_model
    catboost  -> mlflow.sklearn.log_model (pyfunc wrapper)
    others    -> mlflow.sklearn.log_model

Also provides helpers for logging dicts, figures, local files, and dataset
metadata as MLflow artifacts.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from src.mlflow.mlflow_manager import MLflowManager
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ArtifactLogger:
    """
    High-level artifact logging interface for Bakewell runs.

    Parameters
    ----------
    manager:
        Initialised :class:`~src.mlflow.mlflow_manager.MLflowManager`.
    """

    def __init__(self, manager: MLflowManager) -> None:
        self.manager = manager

    # -------------------------------------------------------------------------
    # Model artifacts
    # -------------------------------------------------------------------------

    def log_model(
        self,
        model: Any,
        algorithm: str,
        artifact_path: str = "model",
        registered_model_name: str | None = None,
        input_example: Any | None = None,
    ) -> str | None:
        """
        Log a fitted estimator as an MLflow model artifact.

        Dispatches to the correct MLflow flavour.  Returns the run-relative
        model URI (e.g. ``"runs:/<run_id>/model"``) or None if disabled.

        Parameters
        ----------
        model:
            Fitted estimator.
        algorithm:
            One of: ``"xgboost"``, ``"lightgbm"``, ``"catboost"``, or any
            scikit-learn compatible algorithm name.
        artifact_path:
            Sub-path within the run's artifact store.
        registered_model_name:
            If provided, registers the logged model in the Model Registry.
        input_example:
            Optional sample input for schema inference.
        """
        if not self.manager.is_enabled():
            return None

        import mlflow

        log_kwargs: dict[str, Any] = {
            "artifact_path": artifact_path,
            "registered_model_name": registered_model_name,
        }
        if input_example is not None:
            log_kwargs["input_example"] = input_example

        try:
            if algorithm == "xgboost":
                import mlflow.xgboost
                info = mlflow.xgboost.log_model(model, **log_kwargs)
            elif algorithm == "lightgbm":
                import mlflow.lightgbm
                info = mlflow.lightgbm.log_model(model, **log_kwargs)
            else:
                # sklearn covers RF, ExtraTrees, GradientBoosting, CatBoost (via pyfunc)
                import mlflow.sklearn
                info = mlflow.sklearn.log_model(model, **log_kwargs)

            run_id = mlflow.active_run().info.run_id if mlflow.active_run() else None
            model_uri = f"runs:/{run_id}/{artifact_path}" if run_id else None
            logger.info(
                "[ArtifactLogger] Logged model ({a}) -> {p}",
                a=algorithm, p=artifact_path,
            )
            return model_uri
        except Exception as exc:
            logger.warning("[ArtifactLogger] log_model failed: {e}", e=exc)
            return None

    # -------------------------------------------------------------------------
    # Dict / JSON artifacts
    # -------------------------------------------------------------------------

    def log_dict(self, data: dict[str, Any], artifact_file: str) -> None:
        """Log a Python dict as a JSON artifact."""
        if not self.manager.is_enabled():
            return
        import mlflow
        try:
            mlflow.log_dict(data, artifact_file)
        except Exception as exc:
            logger.warning("[ArtifactLogger] log_dict({f}) failed: {e}", f=artifact_file, e=exc)

    def log_dataset_metadata(self, metadata: dict[str, Any]) -> None:
        """Log :class:`~src.training.data.DatasetMeta` as JSON."""
        self.log_dict(metadata, "dataset/metadata.json")

    def log_feature_importance(self, importance: dict[str, float]) -> None:
        """Log feature importance scores as JSON."""
        self.log_dict(importance, "evaluation/feature_importance.json")

    def log_fold_results(self, fold_data: list[dict[str, Any]]) -> None:
        """Log per-fold CV metrics as JSON."""
        self.log_dict({"folds": fold_data}, "evaluation/cv_folds.json")

    def log_best_params(self, params: dict[str, Any]) -> None:
        """Log best hyperparameters as JSON."""
        self.log_dict(params, "tuning/best_params.json")

    def log_training_config(self, config: dict[str, Any]) -> None:
        """Log the training configuration snapshot as JSON."""
        self.log_dict(config, "config/training_config.json")

    # -------------------------------------------------------------------------
    # Figure artifacts
    # -------------------------------------------------------------------------

    def log_figure(self, figure: Any, artifact_file: str) -> None:
        """
        Log a Matplotlib or Plotly figure as an artifact.

        For Matplotlib: figure is a ``plt.Figure``.
        For Plotly: figure is a ``plotly.graph_objects.Figure``.
        """
        if not self.manager.is_enabled():
            return
        import mlflow

        try:
            # Detect figure type
            fig_type = type(figure).__module__

            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp) / Path(artifact_file).name
                if "matplotlib" in fig_type:
                    figure.savefig(str(tmp_path), bbox_inches="tight", dpi=150)
                elif "plotly" in fig_type:
                    # Prefer HTML for interactive plots; PNG as fallback
                    if artifact_file.endswith(".html"):
                        figure.write_html(str(tmp_path))
                    else:
                        figure.write_image(str(tmp_path))
                else:
                    raise TypeError(f"Unsupported figure type: {fig_type}")

                mlflow.log_artifact(str(tmp_path), artifact_path=str(Path(artifact_file).parent))
                logger.debug("[ArtifactLogger] Logged figure -> {f}", f=artifact_file)
        except Exception as exc:
            logger.warning("[ArtifactLogger] log_figure({f}) failed: {e}", f=artifact_file, e=exc)

    # -------------------------------------------------------------------------
    # Local file artifacts
    # -------------------------------------------------------------------------

    def log_local_artifact(self, local_path: Path | str, artifact_path: str = "") -> None:
        """Log any local file or directory as an MLflow artifact."""
        if not self.manager.is_enabled():
            return
        import mlflow
        try:
            mlflow.log_artifact(str(local_path), artifact_path=artifact_path or None)
            logger.debug("[ArtifactLogger] Logged artifact: {p}", p=local_path)
        except Exception as exc:
            logger.warning("[ArtifactLogger] log_local_artifact failed: {e}", e=exc)
