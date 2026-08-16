"""
src.training.runner
====================
Training orchestrator -- the single public entry point for Phase 5+.

``TrainingRunner.run()``
    1. Loads training data via :class:`~src.training.data.TrainingDataLoader`.
    2. Iterates over requested model specs.
    3. Trains each model with :class:`~src.training.trainer.CrossValidationTrainer`.
    4. Persists metrics + artefacts via :class:`~src.training.metrics.MetricsStore`.
    5. Prints a Rich comparison table sorted by CV RMSE.

``TrainingSummary``
    Carries all :class:`~src.training.trainer.ModelResult` objects plus a
    leaderboard DataFrame and the best model result.

MLflow readiness (Phase 6 hooks)
---------------------------------
``TrainingRunner.__init__`` accepts an optional ``mlflow_manager`` parameter.
In Phase 5 it is stored but unused.  Phase 6 will activate it to:
- Initialise the MLflow experiment before training starts.
- Wrap each model's train+evaluate loop in an ExperimentTracker context.
- Log dataset metadata, hyperparameters, CV metrics, and artefacts per run.

The ``run()`` method has inline Phase 6 comments at each hook point.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import pandas as pd
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from sqlalchemy import Engine

from src.training.data import TrainingDataLoader, TrainingDataset
from src.training.metrics import MetricsStore
from src.training.models import ModelRegistry, ModelSpec
from src.training.trainer import CrossValidationTrainer, ModelResult
from src.utils.logging import get_logger

# Phase 6: from src.mlflow.mlflow_manager import MLflowManager

logger = get_logger(__name__)
console = Console()


@dataclass
class TrainingSummary:
    """
    Results from a complete training run.

    Attributes
    ----------
    session_id:       Timestamp-based session identifier.
    dataset:          The :class:`~src.training.data.TrainingDataset` used.
    results:          List of :class:`~src.training.trainer.ModelResult`, one per model.
    leaderboard:      DataFrame sorted by CV RMSE (ascending).
    best:             The :class:`~src.training.trainer.ModelResult` with lowest CV RMSE.
    elapsed_s:        Wall-clock seconds for the full run.
    """

    session_id: str
    dataset: TrainingDataset
    results: list[ModelResult] = field(default_factory=list)
    leaderboard: pd.DataFrame = field(default_factory=pd.DataFrame)
    best: Optional[ModelResult] = None
    elapsed_s: float = 0.0

    def print_leaderboard(self) -> None:
        """Render the leaderboard as a Rich table."""
        table = Table(
            title=f"[bold cyan]Bakewell Model Leaderboard -- Session {self.session_id}[/bold cyan]",
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("Rank", style="dim", width=5, justify="right")
        table.add_column("Model", style="cyan", no_wrap=True, min_width=22)
        table.add_column("CV RMSE", justify="right")
        table.add_column("+-CV Std", justify="right")
        table.add_column("CV MAE", justify="right")
        table.add_column("CV R2", justify="right")
        table.add_column("Test RMSE", justify="right")
        table.add_column("Test R2", justify="right")
        table.add_column("Time(s)", justify="right")

        for rank, result in enumerate(self.results, start=1):
            is_best = result.spec.name == (self.best.spec.name if self.best else "")
            style = "bold green" if is_best else ""
            table.add_row(
                str(rank),
                result.spec.name + (" *" if is_best else ""),
                f"{result.cv_rmse_mean:.4f}",
                f"{result.cv_rmse_std:.4f}",
                f"{result.cv_mae_mean:.4f}",
                f"{result.cv_r2_mean:.4f}",
                f"{result.test_rmse:.4f}",
                f"{result.test_r2:.4f}",
                f"{result.training_time_s:.1f}",
                style=style,
            )

        console.print(table)
        console.print(
            f"\n[bold]Session:[/bold] {self.session_id}  |  "
            f"[bold]Total time:[/bold] {self.elapsed_s:.1f}s  |  "
            f"[bold]Samples:[/bold] train={self.dataset.n_train} / test={self.dataset.n_test}  |  "
            f"[bold]Features:[/bold] {self.dataset.n_features}  |  "
            f"[bold]Target:[/bold] {self.dataset.target_col}"
        )


class TrainingRunner:
    """
    Orchestrates the full training workflow.

    Parameters
    ----------
    engine:
        SQLAlchemy engine connected to the Bakewell MySQL database.
    n_folds:
        CV folds.  Default 5.
    horizon_days:
        Forward spend window for target derivation.  Default 90.
    test_size:
        Held-out test fraction.  Default 0.2.
    random_state:
        Reproducibility seed applied to data splitting and all models.
    model_dir:
        Root directory for joblib artefacts.  Default ``"models"``.
    model_version:
        Semantic version stored in ``training_metrics``.  Default ``"0.1.0"``.
    parquet_path:
        Optional path to a Phase 4 Parquet file with additional features.
    mlflow_manager:
        Optional MLflowManager.  Phase 5: accepted but unused (no MLflow calls
        are made).  Phase 6: activates experiment tracking, parameter logging,
        and artifact storage for each training run.
    """

    def __init__(
        self,
        engine: Engine,
        n_folds: int = 5,
        horizon_days: int = 90,
        test_size: float = 0.2,
        random_state: int = 42,
        model_dir: str = "models",
        model_version: str = "0.1.0",
        parquet_path: Optional[str] = None,
        mlflow_manager: Optional[object] = None,
    ) -> None:
        self.engine = engine
        self.n_folds = n_folds
        self.horizon_days = horizon_days
        self.test_size = test_size
        self.random_state = random_state
        self.model_dir = model_dir
        self.model_version = model_version
        self.parquet_path = parquet_path
        # Phase 5: stored but no-op.  Phase 6: self._mlflow = mlflow_manager
        self._mlflow_manager = mlflow_manager

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def run(
        self,
        model_names: Optional[list[str]] = None,
        dry_run: bool = False,
    ) -> TrainingSummary:
        """
        Execute the full training pipeline for all (or selected) models.

        Parameters
        ----------
        model_names:
            Subset of models to train.  ``None`` trains all 10.
        dry_run:
            If ``True``, train but skip MySQL INSERT and joblib serialization.

        Returns
        -------
        TrainingSummary
        """
        session_id = datetime.now().strftime("%Y%m%dT%H%M%S")
        t_total_start = time.perf_counter()

        console.rule(
            f"[bold cyan]Bakewell Training Pipeline -- Session {session_id}[/bold cyan]"
        )

        # Phase 6 hook -- initialise MLflow experiment before any runs:
        # if self._mlflow_manager:
        #     self._mlflow_manager.initialize()

        # 1. Load data ---------------------------------------------------------
        console.print("[dim]Loading training dataset from MySQL...[/dim]")
        loader = TrainingDataLoader(
            engine=self.engine,
            horizon_days=self.horizon_days,
            test_size=self.test_size,
            random_state=self.random_state,
            parquet_path=self.parquet_path,
        )
        dataset = loader.load()
        console.print(f"[green]Dataset ready -- {dataset.summary()}[/green]\n")

        if dataset.meta.get("autoregressive_fallback"):
            console.print(
                "[yellow]Warning: Using autoregressive fallback target (total_spend_365d). "
                "Forward-window labels will be available after your feature date "
                f"+ {self.horizon_days} days.[/yellow]\n"
            )

        # Phase 6 hook -- log dataset metadata to MLflow:
        # if self._mlflow_manager and self._mlflow_manager.is_enabled():
        #     artifact_logger = ArtifactLogger(self._mlflow_manager)
        #     artifact_logger.log_dataset_metadata(dataset.dataset_meta.as_dict())

        # 2. Select models -----------------------------------------------------
        specs: list[ModelSpec] = (
            ModelRegistry.all() if model_names is None
            else ModelRegistry.filter(model_names)
        )

        # 3. Metrics store -----------------------------------------------------
        store = MetricsStore(
            engine=self.engine,
            model_dir=self.model_dir,
            model_version=self.model_version,
            session_id=session_id,
        )

        trainer = CrossValidationTrainer(
            n_folds=self.n_folds,
            random_state=self.random_state,
        )

        results: list[ModelResult] = []
        failed: list[str] = []

        # 4. Train each model --------------------------------------------------
        # Phase 6 hook: wrap the loop body in ExperimentTracker.start_run():
        # tracker = ExperimentTracker(self._mlflow_manager)
        # with tracker.start_run(run_name=f"{spec.name}_{session_id}") as run_ctx:
        #     tracker.log_params(result.model.get_params())
        #     tracker.log_metrics({"cv_rmse_mean": result.cv_rmse_mean, ...})
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            for spec in specs:
                task_id = progress.add_task(
                    f"[cyan]Training {spec.name}...", total=None
                )
                try:
                    result = trainer.train(
                        spec=spec,
                        X_train=dataset.X_train,
                        y_train=dataset.y_train,
                        X_test=dataset.X_test,
                        y_test=dataset.y_test,
                    )

                    if not dry_run:
                        store.save(result)

                    results.append(result)
                    progress.update(
                        task_id,
                        description=(
                            f"[green]Done: {spec.name} -- "
                            f"CV RMSE {result.cv_rmse_mean:.4f} "
                            f"({result.training_time_s:.1f}s)"
                        ),
                    )
                except Exception as exc:
                    failed.append(spec.name)
                    logger.exception("[Runner] %s failed: %s", spec.name, exc)
                    progress.update(
                        task_id,
                        description=f"[red]FAILED: {spec.name} -- {exc}",
                    )

        # 5. Sort by CV RMSE ---------------------------------------------------
        results.sort(key=lambda r: r.cv_rmse_mean)
        best = results[0] if results else None

        leaderboard = pd.DataFrame([
            {
                "model": r.spec.name,
                "cv_rmse_mean": r.cv_rmse_mean,
                "cv_rmse_std": r.cv_rmse_std,
                "cv_mae_mean": r.cv_mae_mean,
                "cv_r2_mean": r.cv_r2_mean,
                "test_rmse": r.test_rmse,
                "test_mae": r.test_mae,
                "test_r2": r.test_r2,
                "train_r2": r.train_r2,
                "training_time_s": r.training_time_s,
            }
            for r in results
        ])

        elapsed = time.perf_counter() - t_total_start
        summary = TrainingSummary(
            session_id=session_id,
            dataset=dataset,
            results=results,
            leaderboard=leaderboard,
            best=best,
            elapsed_s=elapsed,
        )

        # 6. Print leaderboard -------------------------------------------------
        if results:
            summary.print_leaderboard()

        if failed:
            console.print(f"\n[red]Failed models: {', '.join(failed)}[/red]")

        if dry_run:
            console.print("\n[dim]Dry run -- MySQL metrics and joblib artefacts skipped.[/dim]")

        if best:
            console.print(
                f"\n[bold green]Best model: {best.spec.name} "
                f"(CV RMSE = {best.cv_rmse_mean:.4f})[/bold green]"
            )

        return summary
