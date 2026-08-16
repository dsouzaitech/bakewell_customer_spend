"""
src.evaluation.evaluator
=========================
Model evaluation orchestrator -- Phase 7.

``ModelEvaluationResult``
    Complete evaluation output for a single model: metrics (test + train),
    paths to saved plots, SHAP result, MLflow run ID.

``EvaluationOrchestrator``
    High-level coordinator:

    1. Load dataset from MySQL (same horizon used during training).
    2. Query ``training_metrics`` to find models to evaluate.
    3. Load each model from its joblib artefact path.
    4. Compute RMSE / MAE / MAPE / R2 on test and train splits.
    5. Generate residuals, pred-vs-actual, error distribution, SHAP plots.
    6. Save plots under ``reports/evaluation/{session_id}/{model_name}/``.
    7. Log everything (metrics + plots + config) to an MLflow evaluation run.
    8. Insert metrics into MySQL ``model_evaluations``.
    9. Generate HTML comparison report.
    10. Find best model by test RMSE, register it, and optionally promote to
        Production.

MLflow experiment
-----------------
Uses a SEPARATE experiment (``bakewell-model-evaluation``) so evaluation
runs do not pollute training or tuning experiments.

Best-model selection
--------------------
Best = lowest test RMSE from ``model_evaluations`` across the current
evaluation session.  The winning model is auto-registered as
``bakewell-spend-predictor`` and transitioned to Production.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from src.evaluation.metrics import EvaluationMetrics, compute_metrics
from src.evaluation.plots import (
    plot_error_distribution,
    plot_model_comparison,
    plot_model_comparison_grid,
    plot_pred_vs_actual,
    plot_residuals,
)
from src.evaluation.reporter import ReportSummary, generate_html_report
from src.evaluation.shap_explainer import (
    SHAPExplainer,
    plot_shap_bar,
    plot_shap_summary,
)
from src.evaluation.store import EvaluationStore
from src.mlflow.artifact_logger import ArtifactLogger
from src.mlflow.experiment_tracker import ExperimentTracker
from src.mlflow.mlflow_manager import MLflowConfig, MLflowManager
from src.mlflow.model_registry import BakewellModelRegistry
from src.training.data import TrainingDataLoader, TrainingDataset
from src.training.persistence import load_model
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class ModelEvaluationResult:
    """
    Complete evaluation output for a single trained model.

    Attributes
    ----------
    model_name:         Display name.
    algorithm:          Algorithm tag.
    training_run_id:    Source ``training_metrics.run_id``.
    test_metrics:       :class:`~src.evaluation.metrics.EvaluationMetrics` on test set.
    train_metrics:      :class:`~src.evaluation.metrics.EvaluationMetrics` on train set.
    plot_paths:         Dict mapping plot name -> absolute Path.
    shap_mean_abs:      Dict feature_name -> mean |SHAP| (or empty if SHAP disabled).
    mlflow_run_id:      MLflow run ID for this model's evaluation run.
    elapsed_s:          Wall-clock time for this model's evaluation.
    error:              Set if evaluation failed for this model.
    """

    model_name: str
    algorithm: str = ""
    training_run_id: str = ""
    test_metrics: EvaluationMetrics | None = None
    train_metrics: EvaluationMetrics | None = None
    plot_paths: dict[str, Path] = field(default_factory=dict)
    shap_mean_abs: dict[str, float] = field(default_factory=dict)
    mlflow_run_id: str | None = None
    elapsed_s: float = 0.0
    error: str | None = None

    @property
    def test_rmse(self) -> float | None:
        return self.test_metrics.rmse if self.test_metrics else None


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


_FETCH_TRAINING_RUNS_SQL = """
SELECT run_id, model_name, algorithm, artefact_path, training_duration_s
FROM training_metrics
ORDER BY created_at DESC
{limit_clause}
"""


class EvaluationOrchestrator:
    """
    Orchestrates full Phase 7 model evaluation.

    Parameters
    ----------
    engine:
        SQLAlchemy engine connected to the Bakewell database.
    mlflow_manager:
        Configured :class:`~src.mlflow.mlflow_manager.MLflowManager`.
    horizon_days:
        Forward-spend window (days) -- must match training.  Default 90.
    test_size:
        Test fraction used during data split.  Default 0.2.
    random_state:
        Seed for reproducible data split.  Default 42.
    report_dir:
        Root directory for generated reports.  Default ``"reports/evaluation"``.
    shap_enabled:
        Whether to compute SHAP values.  Default True.
    shap_max_samples:
        SHAP background sample cap.  Default 500.
    shap_max_display:
        Features in SHAP plots.  Default 20.
    auto_promote:
        Automatically promote best model to Production.  Default True.
    max_recent_runs:
        Limit evaluation to the N most recent training runs (0 = all).
    eval_experiment_name:
        MLflow experiment name for evaluation runs.
    """

    def __init__(
        self,
        engine: Engine,
        mlflow_manager: MLflowManager,
        horizon_days: int = 90,
        test_size: float = 0.2,
        random_state: int = 42,
        report_dir: str | Path = "reports/evaluation",
        shap_enabled: bool = True,
        shap_max_samples: int = 500,
        shap_max_display: int = 20,
        auto_promote: bool = True,
        max_recent_runs: int = 0,
        eval_experiment_name: str = "bakewell-model-evaluation",
    ) -> None:
        self.engine = engine
        self.mlflow_manager = mlflow_manager
        self.horizon_days = horizon_days
        self.test_size = test_size
        self.random_state = random_state
        self.report_dir = Path(report_dir)
        self.shap_enabled = shap_enabled
        self.shap_max_samples = shap_max_samples
        self.shap_max_display = shap_max_display
        self.auto_promote = auto_promote
        self.max_recent_runs = max_recent_runs
        self.eval_experiment_name = eval_experiment_name

        # MLflow helpers
        self._eval_mlflow_manager = self._build_eval_manager()
        self.tracker = ExperimentTracker(self._eval_mlflow_manager)
        self.artifact_logger = ArtifactLogger(self._eval_mlflow_manager)
        self.model_registry = BakewellModelRegistry(self._eval_mlflow_manager)
        self.eval_store = EvaluationStore(engine)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def evaluate_all(
        self,
        model_names: list[str] | None = None,
    ) -> tuple[list[ModelEvaluationResult], ReportSummary]:
        """
        Run full evaluation for all (or selected) trained models.

        Parameters
        ----------
        model_names:
            Subset of model names to evaluate.  ``None`` evaluates all.

        Returns
        -------
        (results, report_summary)
        """
        self._eval_mlflow_manager.initialize()

        session_id = datetime.now().strftime("%Y%m%dT%H%M%S")
        session_dir = self.report_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        # Load dataset
        dataset = self._load_dataset()
        X_train = dataset.X_train.values
        y_train = dataset.y_train.values
        X_test  = dataset.X_test.values
        y_test  = dataset.y_test.values
        feature_names = dataset.feature_names

        # Fetch training runs from MySQL
        training_rows = self._fetch_training_runs(model_names)
        if not training_rows:
            logger.warning("[Evaluator] No training runs found in MySQL.")
            return [], ReportSummary(session_id=session_id, report_dir=session_dir)

        results: list[ModelEvaluationResult] = []
        comparison_records: list[dict[str, Any]] = []

        # Evaluate each model
        for row in training_rows:
            result = self._evaluate_one(
                row=row,
                session_id=session_id,
                session_dir=session_dir,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                feature_names=feature_names,
                dataset_version=dataset.dataset_meta.version,
            )
            results.append(result)

            if result.test_metrics:
                comparison_records.append({
                    "model_name": result.model_name,
                    "algorithm":  result.algorithm,
                    "split":      "test",
                    "rmse":       result.test_metrics.rmse,
                    "mae":        result.test_metrics.mae,
                    "mape":       result.test_metrics.mape,
                    "r2":         result.test_metrics.r2,
                    "n_samples":  result.test_metrics.n_samples,
                })

        # Sort by test RMSE
        results.sort(key=lambda r: r.test_rmse if r.test_rmse is not None else float("inf"))

        # Generate comparison artifacts
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        grid_fig = plot_model_comparison_grid(comparison_records, split="test")
        grid_path = session_dir / "model_comparison_grid.png"
        grid_fig.savefig(str(grid_path), bbox_inches="tight", dpi=130)
        plt.close(grid_fig)

        rmse_fig = plot_model_comparison(comparison_records, metric="rmse")
        rmse_path = session_dir / "model_comparison_rmse.png"
        rmse_fig.savefig(str(rmse_path), bbox_inches="tight", dpi=130)
        plt.close(rmse_fig)

        # HTML report
        html_path = generate_html_report(
            records=comparison_records,
            session_id=session_id,
            report_dir=session_dir,
            comparison_fig=grid_fig,
        )

        # Log comparison artifacts to MLflow (parent session run)
        with self.tracker.start_run(
            run_name=f"evaluation_session_{session_id}",
            tags={
                "phase": "evaluation",
                "n_models": str(len(results)),
                "dataset_version": dataset.dataset_meta.version,
                "session_id": session_id,
            },
        ) as session_ctx:
            self.artifact_logger.log_local_artifact(grid_path,  "comparison")
            self.artifact_logger.log_local_artifact(rmse_path,  "comparison")
            self.artifact_logger.log_local_artifact(html_path,  "reports")
            self.artifact_logger.log_dataset_metadata(dataset.dataset_meta.as_dict())

            # Log best metrics to session run
            if results and results[0].test_metrics:
                best = results[0]
                self.tracker.log_metrics({
                    f"best_test_rmse": best.test_metrics.rmse,
                    f"best_test_mae":  best.test_metrics.mae,
                    f"best_test_r2":   best.test_metrics.r2,
                })
                self.tracker.set_tags({"best_model": best.model_name})

        # Register + promote best model
        if results and results[0].test_metrics:
            best = results[0]
            self._register_and_promote(best, session_id)

        report_summary = ReportSummary(
            session_id=session_id,
            report_dir=session_dir,
            html_report=html_path,
            comparison_chart=grid_path,
        )
        return results, report_summary

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _build_eval_manager(self) -> MLflowManager:
        """Return an MLflowManager pointed at the evaluation experiment."""
        cfg = MLflowConfig(
            tracking_uri=self.mlflow_manager.config.tracking_uri,
            artifact_location=self.mlflow_manager.config.artifact_location,
            experiment_name=self.eval_experiment_name,
            registered_model_name=self.mlflow_manager.config.registered_model_name,
            backend_store_uri=self.mlflow_manager.config.backend_store_uri,
            enabled=self.mlflow_manager.config.enabled,
        )
        return MLflowManager(cfg)

    def _load_dataset(self) -> TrainingDataset:
        loader = TrainingDataLoader(
            engine=self.engine,
            horizon_days=self.horizon_days,
            test_size=self.test_size,
            random_state=self.random_state,
        )
        return loader.load()

    def _fetch_training_runs(
        self, model_names: list[str] | None
    ) -> list[dict[str, Any]]:
        limit_clause = (
            f"LIMIT {self.max_recent_runs}" if self.max_recent_runs > 0 else ""
        )
        sql = _FETCH_TRAINING_RUNS_SQL.format(limit_clause=limit_clause)
        with self.engine.connect() as conn:
            rows = conn.execute(text(sql)).mappings().all()
        result = [dict(r) for r in rows]
        if model_names:
            result = [r for r in result if r["model_name"] in model_names]
        return result

    def _evaluate_one(
        self,
        row: dict[str, Any],
        session_id: str,
        session_dir: Path,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: list[str],
        dataset_version: str,
    ) -> ModelEvaluationResult:
        """Run evaluation for a single model row from training_metrics."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        model_name = row["model_name"]
        algorithm  = row.get("algorithm", "")
        run_id     = row["run_id"]
        artefact_path = row.get("artefact_path", "")

        t_start = time.perf_counter()
        eval_result = ModelEvaluationResult(
            model_name=model_name,
            algorithm=algorithm,
            training_run_id=run_id,
        )

        # Load model
        try:
            model = load_model(Path(artefact_path))
        except Exception as exc:
            logger.warning("[Evaluator] Cannot load {m}: {e}", m=model_name, e=exc)
            eval_result.error = str(exc)
            return eval_result

        # Compute metrics
        y_pred_test  = model.predict(X_test)
        y_pred_train = model.predict(X_train)
        test_metrics  = compute_metrics(y_test,  y_pred_test,  split="test",  model_name=model_name)
        train_metrics = compute_metrics(y_train, y_pred_train, split="train", model_name=model_name)
        eval_result.test_metrics  = test_metrics
        eval_result.train_metrics = train_metrics

        # Per-model output directory
        model_dir = session_dir / model_name.replace(" ", "_").replace("/", "_")
        model_dir.mkdir(parents=True, exist_ok=True)

        # Generate evaluation plots
        plot_paths: dict[str, Path] = {}

        def _save_fig(fig: Any, name: str) -> Path:
            p = model_dir / f"{name}.png"
            fig.savefig(str(p), bbox_inches="tight", dpi=150)
            plt.close(fig)
            return p

        plot_paths["residuals"]         = _save_fig(plot_residuals(y_test, y_pred_test, model_name),          "residuals")
        plot_paths["pred_vs_actual"]    = _save_fig(plot_pred_vs_actual(y_test, y_pred_test, model_name),     "pred_vs_actual")
        plot_paths["error_distribution"]= _save_fig(plot_error_distribution(y_test, y_pred_test, model_name), "error_distribution")

        # SHAP
        shap_result = None
        if self.shap_enabled:
            try:
                explainer = SHAPExplainer(model, feature_names, max_samples=self.shap_max_samples)
                shap_result = explainer.explain(X_test)
                if shap_result:
                    eval_result.shap_mean_abs = shap_result.mean_abs_shap
                    shap_bar_fig = plot_shap_bar(shap_result, max_display=self.shap_max_display, model_name=model_name)
                    plot_paths["shap_bar"] = _save_fig(shap_bar_fig, "shap_bar")
                    try:
                        shap_sum_fig = plot_shap_summary(shap_result, X_test[:self.shap_max_samples], max_display=self.shap_max_display, model_name=model_name)
                        plot_paths["shap_summary"] = _save_fig(shap_sum_fig, "shap_summary")
                    except Exception as exc:
                        logger.warning("[Evaluator] SHAP summary plot failed: {e}", e=exc)
            except Exception as exc:
                logger.warning("[Evaluator] SHAP failed for {m}: {e}", m=model_name, e=exc)

        eval_result.plot_paths = plot_paths

        # MLflow: one run per model
        with self.tracker.start_run(
            run_name=f"eval_{model_name}_{session_id}",
            tags={
                "phase": "evaluation",
                "model_name": model_name,
                "algorithm": algorithm,
                "training_run_id": run_id,
                "dataset_version": dataset_version,
                "session_id": session_id,
            },
        ) as run_ctx:
            # Log metrics
            self.tracker.log_metrics({**test_metrics.as_dict(), **train_metrics.as_dict()})

            # Log SHAP importances
            if eval_result.shap_mean_abs:
                self.artifact_logger.log_dict(eval_result.shap_mean_abs, "shap/mean_abs_shap.json")
                self.artifact_logger.log_feature_importance(eval_result.shap_mean_abs)

            # Log all plot artifacts
            for name, path in plot_paths.items():
                if path.exists():
                    self.artifact_logger.log_local_artifact(path, artifact_path="plots")

            eval_result.mlflow_run_id = run_ctx.mlflow_run_id

        # MySQL persistence
        eval_run_id = f"{session_id}_{model_name}"
        for metrics in (test_metrics, train_metrics):
            try:
                self.eval_store.save(
                    eval_run_id=eval_run_id,
                    model_name=model_name,
                    metrics=metrics,
                    training_run_id=run_id,
                    algorithm=algorithm,
                    dataset_version=dataset_version,
                    mlflow_run_id=eval_result.mlflow_run_id,
                    mlflow_experiment_id=self._eval_mlflow_manager.experiment_id,
                )
            except Exception as exc:
                logger.warning("[Evaluator] MySQL save failed ({m}/{s}): {e}",
                               m=model_name, s=metrics.split, e=exc)

        eval_result.elapsed_s = time.perf_counter() - t_start
        logger.info(
            "[Evaluator] {m}: test_rmse={r:.4f} ({t:.1f}s)",
            m=model_name, r=test_metrics.rmse, t=eval_result.elapsed_s,
        )
        return eval_result

    def _register_and_promote(
        self, best: ModelEvaluationResult, session_id: str
    ) -> None:
        """Register the best model and optionally promote to Production."""
        if not best.mlflow_run_id:
            logger.warning("[Evaluator] No MLflow run_id for best model -- skipping registration.")
            return

        model_uri = f"runs:/{best.mlflow_run_id}/model"
        try:
            mv = self.model_registry.register_model(
                model_uri=model_uri,
                run_id=best.mlflow_run_id,
                description=(
                    f"Best model from evaluation session {session_id}: "
                    f"{best.model_name} (test RMSE={best.test_rmse:.4f})"
                ),
                tags={
                    "session_id": session_id,
                    "test_rmse": str(round(best.test_rmse or 0, 4)),
                    "algorithm": best.algorithm,
                },
            )
            if self.auto_promote and mv.version:
                self.model_registry.promote_to_production(
                    version=mv.version, archive_existing=True
                )
                logger.info(
                    "[Evaluator] Promoted {m} v{v} -> Production",
                    m=best.model_name, v=mv.version,
                )
        except Exception as exc:
            logger.warning("[Evaluator] Registration/promotion failed: {e}", e=exc)
