"""
src.tuning.optimizer
=====================
High-level Optuna orchestrator for the Bakewell HPO pipeline.

``HyperparameterOptimizer``
    1. Calls ``MLflowManager.initialize()`` if not already done.
    2. Opens a parent MLflow run for the study.
    3. Creates an Optuna TPE study with ``MedianPruner``.
    4. Runs ``n_trials`` via :class:`~src.tuning.objective.TuningObjective`
       (each trial is a nested MLflow child run).
    5. Re-trains the best model on the full training set and logs:
       - the model artifact (flavour-aware)
       - feature importance + optimization history + param importance plots
       - best hyperparameters JSON
       - dataset metadata JSON
    6. Registers the best model in the MLflow Model Registry.
    7. Returns an :class:`OptimizationSummary`.

``OptimizationSummary``
    Serialisable dataclass summarising the best trial.  Passed to
    :class:`~src.tuning.store.TuningStore` for MySQL persistence.

``TrialResult``
    Lightweight per-trial record (trial number, params, cv_rmse).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from src.mlflow.artifact_logger import ArtifactLogger
from src.mlflow.experiment_tracker import ExperimentTracker
from src.mlflow.mlflow_manager import MLflowConfig, MLflowManager
from src.mlflow.model_registry import BakewellModelRegistry
from src.training.data import TrainingDataset
from src.training.models import ModelSpec
from src.training.trainer import CrossValidationTrainer
from src.tuning.artifacts import (
    extract_feature_importance,
    plot_feature_importance,
    plot_learning_curves,
    plot_optimization_history,
    plot_param_importances,
)
from src.tuning.objective import TuningObjective
from src.tuning.search_spaces import MODEL_META, ALL_TUNABLE_MODELS, build_estimator
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TrialResult:
    """Lightweight summary of a single Optuna trial."""

    trial_number: int
    params: dict[str, Any]
    cv_rmse: float
    pruned: bool = False


@dataclass
class OptimizationSummary:
    """
    Complete result of a finished :class:`HyperparameterOptimizer` run.

    Used for MySQL persistence via :class:`~src.tuning.store.TuningStore`.
    """

    study_name: str
    model_name: str
    n_trials: int
    best_trial_number: int
    best_cv_rmse: float
    best_cv_mae: float
    best_cv_r2: float
    best_params: dict[str, Any]
    all_trials: list[TrialResult] = field(default_factory=list)
    mlflow_run_id: str | None = None
    mlflow_experiment_id: str | None = None
    dataset_version: str = ""
    feature_count: int = 0
    total_duration_s: float = 0.0
    n_pruned: int = 0
    n_failed: int = 0
    sampler_name: str = "TPESampler"
    pruner_name: str = "MedianPruner"
    registered_model_version: str | None = None


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------


class HyperparameterOptimizer:
    """
    Orchestrates the end-to-end HPO pipeline for a single model.

    Parameters
    ----------
    model_name:
        One of ``"random_forest"``, ``"xgboost"``, ``"lightgbm"``, ``"catboost"``.
    dataset:
        Loaded :class:`~src.training.data.TrainingDataset`.
    mlflow_manager:
        Initialised :class:`~src.mlflow.mlflow_manager.MLflowManager`.
    n_trials:
        Number of Optuna trials.  Default 50.
    n_folds:
        CV folds per trial.  Default 5.
    timeout_s:
        Wall-clock budget in seconds (``None`` = unlimited).
    random_state:
        Seed for reproducibility.  Default 42.
    register_model:
        If True, register the best model in the MLflow Model Registry.
        Default True.
    """

    def __init__(
        self,
        model_name: str,
        dataset: TrainingDataset,
        mlflow_manager: MLflowManager,
        n_trials: int = 50,
        n_folds: int = 5,
        timeout_s: float | None = None,
        random_state: int = 42,
        register_model: bool = True,
    ) -> None:
        if model_name not in ALL_TUNABLE_MODELS:
            raise ValueError(
                f"model_name={model_name!r} not in {ALL_TUNABLE_MODELS}"
            )
        self.model_name = model_name
        self.meta = MODEL_META[model_name]
        self.dataset = dataset
        self.mlflow_manager = mlflow_manager
        self.n_trials = n_trials
        self.n_folds = n_folds
        self.timeout_s = timeout_s
        self.random_state = random_state
        self.register_model = register_model

        self.tracker = ExperimentTracker(mlflow_manager)
        self.artifact_logger = ArtifactLogger(mlflow_manager)
        self.model_registry = BakewellModelRegistry(mlflow_manager)
        self.trainer = CrossValidationTrainer(
            n_folds=n_folds,
            random_state=random_state,
        )

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def run(self) -> OptimizationSummary:
        """
        Execute the full study and return an :class:`OptimizationSummary`.

        Steps:
        1. Ensure MLflow is initialized.
        2. Open parent MLflow run for the study.
        3. Create and optimize Optuna study.
        4. Re-train best model, log artifacts.
        5. Register best model in Model Registry.
        6. Return summary.
        """
        self.mlflow_manager.initialize()

        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        study_name = f"{self.model_name}_{timestamp}"
        parent_run_name = f"{self.meta.display_name}_study_{timestamp}"

        t_start = time.perf_counter()

        summary: OptimizationSummary | None = None

        with self.tracker.start_run(
            run_name=parent_run_name,
            tags={
                "phase": "tuning",
                "model_name": self.model_name,
                "algorithm": self.meta.algorithm,
                "study_name": study_name,
                "dataset_version": self.dataset.dataset_meta.version,
                "feature_count": str(self.dataset.n_features),
                "n_trials_requested": str(self.n_trials),
                "n_folds": str(self.n_folds),
                "random_seed": str(self.random_state),
            },
        ) as parent_ctx:

            # Log dataset metadata to parent run
            self.artifact_logger.log_dataset_metadata(
                self.dataset.dataset_meta.as_dict()
            )

            # Create Optuna study
            study = self._create_study(study_name)

            # Build objective
            objective = TuningObjective(
                model_name=self.model_name,
                trainer=self.trainer,
                dataset=self.dataset,
                tracker=self.tracker,
                artifact_logger=self.artifact_logger,
                log_artifacts=False,  # logs for best trial only (below)
            )

            # Run trials
            logger.info(
                "[Optimizer] Starting study {s} ({n} trials, {f} folds)",
                s=study_name, n=self.n_trials, f=self.n_folds,
            )
            study.optimize(
                objective,
                n_trials=self.n_trials,
                timeout=self.timeout_s,
                show_progress_bar=False,
            )

            total_duration = time.perf_counter() - t_start

            best_trial = study.best_trial
            best_params = best_trial.params
            best_cv_rmse = best_trial.value

            n_pruned = sum(
                1 for t in study.trials
                if t.state.name == "PRUNED"
            )
            n_failed = sum(
                1 for t in study.trials
                if t.state.name == "FAIL"
            )

            logger.info(
                "[Optimizer] Study done: best_cv_rmse={r:.4f} (trial #{t}), "
                "pruned={p}, failed={f}",
                r=best_cv_rmse, t=best_trial.number, p=n_pruned, f=n_failed,
            )

            # Log study-level params + metrics to parent run
            self.tracker.log_params({
                "best_trial_number": best_trial.number,
                "n_trials_completed": len(study.trials),
                "n_pruned": n_pruned,
                **{f"best_{k}": v for k, v in best_params.items()},
            })
            self.tracker.log_metrics({
                "best_cv_rmse": best_cv_rmse,
                "total_duration_s": round(total_duration, 2),
            })

            # Re-train best model on full training set
            best_model_result = self._retrain_best(best_params)
            best_cv_mae = best_model_result.cv_mae_mean
            best_cv_r2 = best_model_result.cv_r2_mean

            # Log final metrics for the best model
            self.tracker.log_metrics({
                "best_cv_mae": best_cv_mae,
                "best_cv_r2": best_cv_r2,
                "best_test_rmse": best_model_result.test_rmse,
                "best_test_r2": best_model_result.test_r2,
            })

            # Log artifacts for best model
            model_uri = self._log_best_artifacts(study, best_model_result)

            # Register in Model Registry
            registered_version: str | None = None
            if self.register_model and model_uri and parent_ctx.mlflow_run_id:
                try:
                    mv = self.model_registry.register_model(
                        model_uri=model_uri,
                        run_id=parent_ctx.mlflow_run_id,
                        description=f"Best {self.meta.display_name} from study {study_name}",
                        tags={"study_name": study_name, "cv_rmse": str(round(best_cv_rmse, 4))},
                    )
                    registered_version = mv.version
                    logger.info(
                        "[Optimizer] Registered model version {v}", v=registered_version
                    )
                except Exception as exc:
                    logger.warning("[Optimizer] Model registration failed: {e}", e=exc)

            # Build trial result list
            all_trials = [
                TrialResult(
                    trial_number=t.number,
                    params=t.params,
                    cv_rmse=t.value if t.value is not None else float("inf"),
                    pruned=(t.state.name == "PRUNED"),
                )
                for t in study.trials
            ]

            summary = OptimizationSummary(
                study_name=study_name,
                model_name=self.model_name,
                n_trials=len(study.trials),
                best_trial_number=best_trial.number,
                best_cv_rmse=best_cv_rmse,
                best_cv_mae=best_cv_mae,
                best_cv_r2=best_cv_r2,
                best_params=best_params,
                all_trials=all_trials,
                mlflow_run_id=parent_ctx.mlflow_run_id,
                mlflow_experiment_id=self.mlflow_manager.experiment_id,
                dataset_version=self.dataset.dataset_meta.version,
                feature_count=self.dataset.n_features,
                total_duration_s=total_duration,
                n_pruned=n_pruned,
                n_failed=n_failed,
                registered_model_version=registered_version,
            )

        return summary

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _create_study(self, study_name: str) -> Any:
        """Create a new Optuna study with TPE + Median pruner."""
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        return optuna.create_study(
            study_name=study_name,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=5,
                n_warmup_steps=2,
            ),
        )

    def _retrain_best(self, best_params: dict[str, Any]) -> Any:
        """
        Re-train the best hyperparameter configuration on the full training set.
        Uses a frozen trial so ``build_estimator`` receives the best params.
        """
        from optuna.trial import FrozenTrial

        class _FrozenParams:
            """Minimal interface to satisfy search_space suggest calls."""
            def __init__(self, params: dict[str, Any]) -> None:
                self._params = params

            def suggest_int(self, name: str, *args, **kwargs) -> int:
                return int(self._params[name])

            def suggest_float(self, name: str, *args, **kwargs) -> float:
                return float(self._params[name])

            def suggest_categorical(self, name: str, choices, **kwargs):
                return self._params[name]

        frozen = _FrozenParams(best_params)
        _, estimator = build_estimator(frozen, self.model_name)

        spec = ModelSpec(
            name=f"{self.meta.display_name}_best",
            algorithm=self.meta.algorithm,
            estimator=estimator,
            early_stopping=self.meta.early_stopping,
        )
        result = self.trainer.train(
            spec=spec,
            X_train=self.dataset.X_train,
            y_train=self.dataset.y_train,
            X_test=self.dataset.X_test,
            y_test=self.dataset.y_test,
        )
        return result

    def _log_best_artifacts(self, study: Any, best_result: Any) -> str | None:
        """Log all best-model artifacts to the parent MLflow run."""
        import matplotlib.pyplot as plt

        # 1. Best hyperparameters JSON
        self.artifact_logger.log_best_params(best_result.spec.estimator.get_params()
                                             if hasattr(best_result.spec.estimator, "get_params")
                                             else {})

        # 2. Optimization history plot
        try:
            fig_hist = plot_optimization_history(study)
            self.artifact_logger.log_figure(fig_hist, "plots/optimization_history.png")
            plt.close(fig_hist)
        except Exception as exc:
            logger.warning("[Optimizer] optimization_history plot failed: {e}", e=exc)

        # 3. Feature importance plot
        try:
            importance = extract_feature_importance(
                best_result.model, self.dataset.feature_names
            )
            if importance:
                self.artifact_logger.log_feature_importance(importance)
                fig_imp = plot_feature_importance(
                    importance, title=f"Feature Importance — {self.meta.display_name} (Best)"
                )
                self.artifact_logger.log_figure(fig_imp, "plots/feature_importance_best.png")
                plt.close(fig_imp)
        except Exception as exc:
            logger.warning("[Optimizer] feature_importance artifact failed: {e}", e=exc)

        # 4. Learning curves (best model)
        try:
            fig_lc = plot_learning_curves(best_result.fold_results, self.meta.display_name)
            self.artifact_logger.log_figure(fig_lc, "plots/learning_curves_best.png")
            plt.close(fig_lc)
        except Exception as exc:
            logger.warning("[Optimizer] learning_curves artifact failed: {e}", e=exc)

        # 5. Hyperparameter importance
        try:
            fig_pi = plot_param_importances(study)
            self.artifact_logger.log_figure(fig_pi, "plots/param_importances.png")
            plt.close(fig_pi)
        except Exception as exc:
            logger.warning("[Optimizer] param_importances artifact failed: {e}", e=exc)

        # 6. Log best model artifact (returns run-relative URI)
        model_uri = self.artifact_logger.log_model(
            model=best_result.model,
            algorithm=self.meta.algorithm,
            artifact_path="model",
            registered_model_name=None,  # registration done separately
        )
        return model_uri
