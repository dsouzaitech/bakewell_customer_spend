"""
src.cli.commands.evaluate
==========================
Typer sub-command group for Phase 7 model evaluation.

Commands
--------
uv run main.py evaluate run
    Evaluate all trained models (RMSE, MAE, MAPE, R2, SHAP, plots, report).

uv run main.py evaluate run --model XGBoost --model LightGBM
    Evaluate specific models only.

uv run main.py evaluate run --no-shap
    Skip SHAP computation (faster for quick checks).

uv run main.py evaluate run --no-promote
    Skip automatic promotion of best model to Production.

uv run main.py evaluate compare
    Show evaluation comparison table from MySQL.

uv run main.py evaluate register --run-id <mlflow_run_id>
    Register a specific MLflow run in the Model Registry.

uv run main.py evaluate promote --version <n>
    Promote a specific model registry version to Production.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from src.utils.logging import get_logger

app = typer.Typer(
    name="evaluate",
    help="Model evaluation — metrics, SHAP, plots, reports, and Model Registry.",
    no_args_is_help=True,
)
console = Console()
logger = get_logger(__name__)


@app.command("run")
def run(
    model: Optional[list[str]] = typer.Option(
        None,
        "--model", "-m",
        help="Model name(s) to evaluate. Repeat for multiple. Default: all trained models.",
    ),
    horizon: int = typer.Option(
        90,
        "--horizon",
        help="Days after feature_date used as the regression target. Must match training.",
        min=7,
    ),
    test_size: float = typer.Option(
        0.2,
        "--test-size",
        help="Test fraction for data split.",
        min=0.05, max=0.5,
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        help="Random seed for reproducible data split.",
    ),
    no_shap: bool = typer.Option(
        False,
        "--no-shap",
        help="Disable SHAP computation (faster).",
    ),
    shap_samples: int = typer.Option(
        500,
        "--shap-samples",
        help="Max samples used for SHAP background / explain set.",
    ),
    no_promote: bool = typer.Option(
        False,
        "--no-promote",
        help="Skip automatic promotion of best model to Production.",
    ),
    report_dir: str = typer.Option(
        "reports/evaluation",
        "--report-dir",
        help="Root directory for evaluation reports.",
    ),
    tracking_uri: Optional[str] = typer.Option(
        None,
        "--tracking-uri",
        help="MLflow tracking URI override.",
    ),
    max_runs: int = typer.Option(
        0,
        "--max-runs",
        help="Limit to N most recent training runs (0 = all).",
        min=0,
    ),
) -> None:
    """
    Evaluate all trained models with RMSE, MAE, MAPE, R2, SHAP, and generate
    residual / pred-vs-actual / error distribution / SHAP plots.

    Saves results to MySQL ``model_evaluations``, logs all artifacts to MLflow,
    generates an HTML comparison report, registers and promotes the best model.
    """
    from hydra import compose, initialize_config_dir

    from src.database.connection import create_engine_from_config
    from src.evaluation.evaluator import EvaluationOrchestrator
    from src.mlflow.mlflow_manager import MLflowConfig, MLflowManager

    console.rule("[bold cyan]Bakewell Model Evaluation -- Phase 7[/bold cyan]")

    with initialize_config_dir(
        config_dir=str(
            Path(__file__).resolve().parents[3] / "config"
        ),
        version_base="1.3",
    ):
        cfg = compose(config_name="config")

    engine = create_engine_from_config(cfg.database)

    mlflow_cfg = MLflowConfig.from_hydra(cfg.mlflow)
    if tracking_uri:
        mlflow_cfg.tracking_uri = tracking_uri
    mlflow_manager = MLflowManager(mlflow_cfg)

    eval_exp_name = getattr(cfg.evaluation, "mlflow_experiment_name",
                            "bakewell-model-evaluation")

    orchestrator = EvaluationOrchestrator(
        engine=engine,
        mlflow_manager=mlflow_manager,
        horizon_days=horizon,
        test_size=test_size,
        random_state=seed,
        report_dir=report_dir,
        shap_enabled=not no_shap,
        shap_max_samples=shap_samples,
        shap_max_display=int(getattr(cfg.evaluation.shap, "max_display", 20)),
        auto_promote=not no_promote,
        max_recent_runs=max_runs,
        eval_experiment_name=eval_exp_name,
    )

    console.print("[dim]Loading dataset and running evaluation...[/dim]\n")

    results, report = orchestrator.evaluate_all(model_names=model or None)

    if not results:
        console.print("[yellow]No evaluation results produced (no trained models found?).[/yellow]")
        raise typer.Exit(1)

    # Print summary table
    table = Table(
        title=f"[bold cyan]Evaluation Results — Session {report.session_id}[/bold cyan]",
        show_header=True, header_style="bold magenta",
    )
    table.add_column("Rank", style="dim", justify="right", width=5)
    table.add_column("Model", style="cyan", min_width=22)
    table.add_column("Test RMSE", justify="right")
    table.add_column("Test MAE",  justify="right")
    table.add_column("Test MAPE", justify="right")
    table.add_column("Test R2",   justify="right")
    table.add_column("Train R2",  justify="right")
    table.add_column("Time(s)",   justify="right")

    for rank, r in enumerate(results, 1):
        is_best = rank == 1 and not r.error
        style = "bold green" if is_best else ("dim red" if r.error else "")
        tm = r.test_metrics
        trm = r.train_metrics
        table.add_row(
            str(rank),
            r.model_name + (" *" if is_best else ""),
            f"{tm.rmse:.4f}"                           if tm else "ERROR",
            f"{tm.mae:.4f}"                            if tm else "-",
            f"{tm.mape:.2f}%" if tm and tm.mape else  "N/A",
            f"{tm.r2:.4f}"                             if tm else "-",
            f"{trm.r2:.4f}"                            if trm else "-",
            f"{r.elapsed_s:.1f}",
            style=style,
        )

    console.print(table)

    if report.html_report and report.html_report.exists():
        console.print(f"\n[dim]Report saved: {report.html_report}[/dim]")
    if report.comparison_chart and report.comparison_chart.exists():
        console.print(f"[dim]Chart saved:  {report.comparison_chart}[/dim]")

    best = results[0]
    if best.test_metrics:
        console.print(
            f"\n[bold green]Best model: {best.model_name} "
            f"(Test RMSE = {best.test_metrics.rmse:.4f} | "
            f"R2 = {best.test_metrics.r2:.4f})[/bold green]"
        )


@app.command("compare")
def compare(
    split: str = typer.Option("test", "--split", help="Split to compare (test | train)."),
    metric: str = typer.Option("rmse", "--metric", help="Sort metric (rmse | mae | r2)."),
    limit: int = typer.Option(30, "--limit", "-n"),
) -> None:
    """Show evaluation comparison table from MySQL model_evaluations."""
    from hydra import compose, initialize_config_dir
    from src.database.connection import create_engine_from_config
    from src.evaluation.store import EvaluationStore

    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[3] / "config"),
        version_base="1.3",
    ):
        cfg = compose(config_name="config")

    engine = create_engine_from_config(cfg.database)
    store = EvaluationStore(engine)
    rows = [r for r in store.list_evaluations(limit=limit) if r.get("split") == split]

    if not rows:
        console.print(f"[yellow]No evaluation results for split={split}.[/yellow]")
        return

    reverse = metric == "r2"
    rows.sort(key=lambda r: (r.get(metric) or float("inf")), reverse=reverse)

    table = Table(
        title=f"[bold cyan]Model Comparison ({split} set, sorted by {metric.upper()})[/bold cyan]",
        show_header=True, header_style="bold magenta",
    )
    table.add_column("Model", style="cyan", min_width=22)
    table.add_column("RMSE",     justify="right")
    table.add_column("MAE",      justify="right")
    table.add_column("MAPE",     justify="right")
    table.add_column("R2",       justify="right")
    table.add_column("Samples",  justify="right")
    table.add_column("MLflow",   style="dim", max_width=10)

    for r in rows:
        mape_str = f"{float(r['mape']):.2f}%" if r.get("mape") else "N/A"
        table.add_row(
            str(r.get("model_name", "")),
            f"{float(r['rmse']):.4f}"  if r.get("rmse") else "-",
            f"{float(r['mae']):.4f}"   if r.get("mae")  else "-",
            mape_str,
            f"{float(r['r2']):.4f}"    if r.get("r2")   else "-",
            str(r.get("n_samples", "")),
            (str(r.get("mlflow_run_id") or "")[:8]) or "-",
        )
    console.print(table)


@app.command("register")
def register(
    run_id: str = typer.Argument(..., help="MLflow run ID to register."),
    description: str = typer.Option("", "--desc", help="Model version description."),
) -> None:
    """Register a specific MLflow run in the Model Registry."""
    from hydra import compose, initialize_config_dir
    from src.mlflow.mlflow_manager import MLflowConfig, MLflowManager
    from src.mlflow.model_registry import BakewellModelRegistry

    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[3] / "config"),
        version_base="1.3",
    ):
        cfg = compose(config_name="config")

    mlflow_manager = MLflowManager(MLflowConfig.from_hydra(cfg.mlflow))
    mlflow_manager.initialize()
    registry = BakewellModelRegistry(mlflow_manager)
    model_uri = f"runs:/{run_id}/model"

    console.print(f"[cyan]Registering {model_uri}...[/cyan]")
    mv = registry.register_model(model_uri=model_uri, run_id=run_id, description=description)
    console.print(
        f"[green]Registered: {mv.name} version {mv.version} (stage={mv.stage})[/green]"
    )


@app.command("promote")
def promote(
    version: str = typer.Argument(..., help="Model Registry version number to promote."),
    stage: str = typer.Option(
        "production",
        "--stage",
        help="Target stage: production | staging.",
    ),
) -> None:
    """Promote a Model Registry version to Production or Staging."""
    from hydra import compose, initialize_config_dir
    from src.mlflow.mlflow_manager import MLflowConfig, MLflowManager
    from src.mlflow.model_registry import BakewellModelRegistry

    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[3] / "config"),
        version_base="1.3",
    ):
        cfg = compose(config_name="config")

    mlflow_manager = MLflowManager(MLflowConfig.from_hydra(cfg.mlflow))
    mlflow_manager.initialize()
    registry = BakewellModelRegistry(mlflow_manager)

    console.print(f"[cyan]Promoting version {version} to {stage}...[/cyan]")
    if stage.lower() == "production":
        mv = registry.promote_to_production(version=version, archive_existing=True)
    else:
        mv = registry.promote_to_staging(version=version)
    console.print(
        f"[green]Promoted: {mv.name} v{mv.version} -> {mv.stage}[/green]"
    )
