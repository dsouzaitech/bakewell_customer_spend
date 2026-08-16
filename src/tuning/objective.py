"""
src.tuning.objective
=====================
Optuna objective function with per-trial MLflow child runs.

``TuningObjective``
    Wraps the CV training loop inside a nested MLflow run so every Optuna
    trial appears as a child of the study's parent run.

    For each trial the following are logged to MLflow:
        params  -- sampled hyperparameters (all string-cast)
        metrics -- cv_rmse, cv_mae, cv_r2, training_duration_s
        tags    -- model_name, algorithm, dataset_version, feature_count,
                   random_seed, training_timestamp, trial_number

    The objective returns the CV RMSE (minimization target).

Usage::

    objective = TuningObjective(
        model_name="xgboost",
        trainer=CrossValidationTrainer(n_folds=5),
        dataset=dataset,
        tracker=experiment_tracker,
        artifact_logger=artifact_logger,
    )
    study.optimize(objective, n_trials=50)
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import TYPE_CHECKING, Any

from src.training.trainer import CrossValidationTrainer
from src.tuning.artifacts import (
    extract_feature_importance,
    plot_feature_importance,
    plot_learning_curves,
)
from src.tuning.search_spaces import MODEL_META, build_estimator
from src.utils.logging import get_logger

if TYPE_CHECKING:
    from src.mlflow.artifact_logger import ArtifactLogger
    from src.mlflow.experiment_tracker import ExperimentTracker
    from src.training.data import TrainingDataset
    from src.training.models import ModelSpec

logger = get_logger(__name__)


class TuningObjective:
    """
    Callable objective for ``optuna.Study.optimize()``.

    Each call (one trial) runs K-fold CV and logs results to a nested
    MLflow run inside the study's parent run.

    Parameters
    ----------
    model_name:
        One of ``"random_forest"``, ``"xgboost"``, ``"lightgbm"``, ``"catboost"``.
    trainer:
        Pre-built :class:`~src.training.trainer.CrossValidationTrainer`.
    dataset:
        Loaded :class:`~src.training.data.TrainingDataset`.
    tracker:
        Active :class:`~src.mlflow.experiment_tracker.ExperimentTracker`
        (with parent run already open).
    artifact_logger:
        :class:`~src.mlflow.artifact_logger.ArtifactLogger` instance.
    log_artifacts:
        If True, log feature importance + learning curve plots per trial.
        Disable for speed during large studies (artifacts are logged once
        for the best trial by HyperparameterOptimizer).
        Default False.
    """

    def __init__(
        self,
        model_name: str,
        trainer: CrossValidationTrainer,
        dataset: "TrainingDataset",
        tracker: "ExperimentTracker",
        artifact_logger: "ArtifactLogger",
        log_artifacts: bool = False,
    ) -> None:
        self.model_name = model_name
        self.meta = MODEL_META[model_name]
        self.trainer = trainer
        self.dataset = dataset
        self.tracker = tracker
        self.artifact_logger = artifact_logger
        self.log_artifacts = log_artifacts

        # Cache dataset-level context (logged as tags on every child run)
        dm = dataset.dataset_meta
        self._dataset_tags: dict[str, str] = {
            "dataset_version": dm.version,
            "feature_engineering_version": dm.feature_engineering_version,
            "preprocessing_version": dm.preprocessing_version,
            "model_name": model_name,
            "algorithm": self.meta.algorithm,
        }

    # -------------------------------------------------------------------------
    # Optuna callable
    # -------------------------------------------------------------------------

    def __call__(self, trial: Any) -> float:
        """
        Sample hyperparameters, run CV, log to MLflow child run.

        Raises ``optuna.exceptions.TrialPruned`` if the trainer prunes.

        Returns
        -------
        float
            CV RMSE of this trial (minimized by Optuna).
        """
        import optuna

        params, estimator = build_estimator(trial, self.model_name)

        # Build a minimal ModelSpec so CrossValidationTrainer can accept it
        from src.training.models import ModelSpec
        spec = ModelSpec(
            name=self.meta.display_name,
            algorithm=self.meta.algorithm,
            estimator=estimator,
            early_stopping=self.meta.early_stopping,
        )

        run_name = f"{self.model_name}_trial_{trial.number}"
        tags: dict[str, str] = {
            **self._dataset_tags,
            "trial_number": str(trial.number),
            "random_seed": str(self.trainer.random_state),
            "training_timestamp": datetime.now().isoformat(timespec="seconds"),
            "feature_count": str(self.dataset.n_features),
        }

        t_start = time.perf_counter()

        with self.tracker.start_run(run_name=run_name, tags=tags, nested=True) as run_ctx:
            try:
                result = self.trainer.train(
                    spec=spec,
                    X_train=self.dataset.X_train,
                    y_train=self.dataset.y_train,
                    X_test=self.dataset.X_test,
                    y_test=self.dataset.y_test,
                    optuna_trial=trial,
                )
            except optuna.exceptions.TrialPruned:
                raise  # Re-raise so Optuna records pruned status

            duration = time.perf_counter() - t_start

            # Log all hyperparameters
            self.tracker.log_params(params)

            # Log metrics
            self.tracker.log_metrics({
                "cv_rmse": result.cv_rmse_mean,
                "cv_rmse_std": result.cv_rmse_std,
                "cv_mae": result.cv_mae_mean,
                "cv_r2": result.cv_r2_mean,
                "test_rmse": result.test_rmse,
                "test_r2": result.test_r2,
                "training_duration_s": round(duration, 2),
            })

            # Log artifacts only if requested (expensive per trial)
            if self.log_artifacts:
                self._log_trial_artifacts(result)

            logger.info(
                "[Objective] Trial {t}: cv_rmse={r:.4f} ({m})",
                t=trial.number, r=result.cv_rmse_mean, m=self.model_name,
            )

        return result.cv_rmse_mean

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _log_trial_artifacts(self, result: Any) -> None:
        """Log feature importance and learning curve plots for a trial."""
        try:
            importance = extract_feature_importance(
                result.model, self.dataset.feature_names
            )
            if importance:
                fig = plot_feature_importance(
                    importance,
                    title=f"Feature Importance — {self.meta.display_name}",
                )
                self.artifact_logger.log_figure(
                    fig, f"plots/feature_importance.png"
                )
                import matplotlib.pyplot as plt
                plt.close(fig)

            lc_fig = plot_learning_curves(result.fold_results, self.meta.display_name)
            self.artifact_logger.log_figure(lc_fig, "plots/learning_curves.png")
            import matplotlib.pyplot as plt
            plt.close(lc_fig)
        except Exception as exc:
            logger.warning("[Objective] Artifact logging failed: {e}", e=exc)
