"""
src.cli.commands.predict
=========================
Typer sub-command group for Phase 8 production predictions.

Commands
--------
uv run main.py predict run
    Batch-score all customers using the Production MLflow model.
    Saves to monthly_predictions MySQL + exports CSV + logs to MLflow.

uv run main.py predict run --year 2025 --month 3
    Score all customers for a specific prediction month.

uv run main.py predict customer <customer_id>
    Single-customer prediction.

uv run main.py predict list
    Show recent predictions from MySQL monthly_predictions.

uv run main.py predict list --year 2025 --month 3
    Show predictions for a specific month.

uv run main.py predict export
    Export the most recent predictions to CSV.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from src.utils.logging import get_logger

app = typer.Typer(
    name="predict",
    help=(
        "Production prediction pipeline — load the registered Production model "
        "from MLflow, score customers, persist to MySQL, and export CSV reports."
    ),
    no_args_is_help=True,
)
console = Console()
logger = get_logger(__name__)


def _build_pipeline(
    cfg: object,
    no_db: bool = False,
    no_csv: bool = False,
    no_mlflow: bool = False,
    report_dir: str = "reports/predictions",
    tracking_uri: Optional[str] = None,
):
    """Shared pipeline factory."""
    from src.database.connection import create_engine_from_config
    from src.mlflow.mlflow_manager import MLflowConfig, MLflowManager
    from src.prediction.pipeline import PredictionPipeline

    engine = create_engine_from_config(cfg.database)
    mlflow_cfg = MLflowConfig.from_hydra(cfg.mlflow)
    if tracking_uri:
        mlflow_cfg.tracking_uri = tracking_uri
    mlflow_manager = MLflowManager(mlflow_cfg)

    horizon = int(getattr(cfg, "prediction", object()).horizon_days if hasattr(cfg, "prediction") else 90)

    return PredictionPipeline(
        engine=engine,
        mlflow_manager=mlflow_manager,
        stage="Production",
        report_dir=report_dir,
        save_to_db=not no_db,
        export_csv=not no_csv,
        log_to_mlflow=not no_mlflow,
        horizon_days=horizon,
    )


def _load_config():
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[3] / "config"),
        version_base="1.3",
    ):
        return compose(config_name="config")


@app.command("run")
def run(
    year: Optional[int] = typer.Option(
        None,
        "--year", "-y",
        help="Prediction label year. Defaults to next calendar month's year.",
    ),
    month: Optional[int] = typer.Option(
        None,
        "--month", "-m",
        help="Prediction label month (1-12). Defaults to next calendar month.",
    ),
    customer_ids: Optional[list[int]] = typer.Option(
        None,
        "--customer", "-c",
        help="Score specific customer ID(s). Repeat for multiple. Default: all.",
    ),
    no_db: bool = typer.Option(
        False,
        "--no-db",
        help="Skip INSERT into monthly_predictions.",
    ),
    no_csv: bool = typer.Option(
        False,
        "--no-csv",
        help="Skip CSV export.",
    ),
    no_mlflow: bool = typer.Option(
        False,
        "--no-mlflow",
        help="Skip MLflow inference logging.",
    ),
    report_dir: str = typer.Option(
        "reports/predictions",
        "--report-dir",
        help="Root directory for CSV exports.",
    ),
    tracking_uri: Optional[str] = typer.Option(
        None,
        "--tracking-uri",
        help="MLflow tracking URI override.",
    ),
) -> None:
    """
    Batch-score all (or selected) customers using the Production MLflow model.

    Loads the latest Production model from the MLflow Model Registry, prepares
    features from MySQL customer_features, validates inputs, generates predictions,
    persists to monthly_predictions, exports CSV, and logs inference metadata to MLflow.
    """
    console.rule("[bold cyan]Bakewell Prediction Pipeline -- Phase 8[/bold cyan]")

    cfg = _load_config()
    pipeline = _build_pipeline(cfg, no_db, no_csv, no_mlflow, report_dir, tracking_uri)

    # Show which model we'll load
    console.print(
        f"[dim]Loading Production model: {pipeline.model_name}...[/dim]"
    )
    try:
        loaded = pipeline.load_model()
    except RuntimeError as exc:
        console.print(f"[red]ERROR: {exc}[/red]")
        console.print(
            "[yellow]Hint: Run 'uv run main.py evaluate run' to register a Production model.[/yellow]"
        )
        raise typer.Exit(1)

    console.print(
        f"[green]Model loaded: {loaded.model_name} v{loaded.model_version} "
        f"({loaded.algorithm})[/green]\n"
    )

    console.print("[dim]Scoring customers...[/dim]")
    result = pipeline.predict_batch(
        customer_ids=customer_ids or None,
        prediction_year=year,
        prediction_month=month,
    )

    # Summary output
    import numpy as np
    console.print(f"\n[bold green]Predictions complete.[/bold green]")
    console.print(
        f"  Customers scored:     [cyan]{result.batch_size:,}[/cyan]\n"
        f"  Prediction period:    [cyan]{result.prediction_year}-{result.prediction_month:02d}[/cyan]\n"
        f"  Inference duration:   [cyan]{result.inference_duration_s:.3f}s[/cyan]\n"
        f"  Model version:        [cyan]v{result.model_version}[/cyan]\n"
        f"  MLflow run ID:        [dim]{result.mlflow_run_id[:12]}...[/dim]\n"
        f"\n"
        f"  Mean predicted spend: [cyan]{np.mean(result.predictions):.2f}[/cyan]\n"
        f"  Total predicted spend:[cyan]{np.sum(result.predictions):,.2f}[/cyan]\n"
        f"  P90 predicted spend:  [cyan]{np.percentile(result.predictions, 90):.2f}[/cyan]"
    )

    if result.csv_path:
        console.print(f"\n[dim]CSV exported: {result.csv_path}[/dim]")
    if not no_db:
        console.print(
            f"[dim]Saved {result.batch_size} rows -> monthly_predictions "
            f"({result.prediction_year}-{result.prediction_month:02d})[/dim]"
        )


@app.command("customer")
def predict_customer(
    customer_id: int = typer.Argument(..., help="Customer ID to score."),
    year: Optional[int] = typer.Option(None, "--year", "-y"),
    month: Optional[int] = typer.Option(None, "--month", "-m"),
    no_db: bool = typer.Option(False, "--no-db"),
    no_csv: bool = typer.Option(False, "--no-csv"),
    tracking_uri: Optional[str] = typer.Option(None, "--tracking-uri"),
) -> None:
    """Predict spend for a single customer."""
    console.rule(f"[bold cyan]Single Customer Prediction — ID {customer_id}[/bold cyan]")

    cfg = _load_config()
    pipeline = _build_pipeline(cfg, no_db, no_csv, False, "reports/predictions", tracking_uri)

    try:
        result = pipeline.predict_single(
            customer_id=customer_id,
            prediction_year=year,
            prediction_month=month,
        )
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)

    predicted = float(result.predictions[0])
    console.print(
        f"\n[bold]Customer ID:[/bold]  {customer_id}\n"
        f"[bold]Period:[/bold]       {result.prediction_year}-{result.prediction_month:02d}\n"
        f"[bold]Predicted spend:[/bold] [bold green]{predicted:,.2f}[/bold green]\n"
        f"[bold]Model:[/bold]        {result.model_name} v{result.model_version} ({result.algorithm})\n"
        f"[bold]Inference time:[/bold]{result.inference_duration_s*1000:.1f}ms"
    )


@app.command("list")
def list_predictions(
    year: Optional[int]  = typer.Option(None, "--year",  "-y", help="Filter by year."),
    month: Optional[int] = typer.Option(None, "--month", "-m", help="Filter by month (1-12)."),
    limit: int = typer.Option(30, "--limit", "-n", help="Max rows to display."),
) -> None:
    """Show recent predictions from MySQL monthly_predictions."""
    cfg = _load_config()
    from src.database.connection import create_engine_from_config
    from src.prediction.store import PredictionStore

    engine = create_engine_from_config(cfg.database)
    store = PredictionStore(engine)

    if year and month:
        rows = store.get_by_month(year, month)
        title = f"Predictions — {year}-{month:02d}"
    else:
        rows = store.list_predictions(limit=limit)
        title = "Recent Predictions"

    if not rows:
        console.print("[yellow]No predictions found.[/yellow]")
        return

    table = Table(
        title=f"[bold cyan]{title}[/bold cyan]",
        show_header=True, header_style="bold magenta",
    )
    table.add_column("Customer ID", justify="right")
    table.add_column("Year",  justify="right")
    table.add_column("Month", justify="right")
    table.add_column("Predicted Spend", justify="right")
    table.add_column("Run ID", style="dim", max_width=20)
    table.add_column("Predicted At", style="dim")

    for r in rows[:limit]:
        table.add_row(
            str(r.get("customer_id", "")),
            str(r.get("prediction_year",  "")),
            str(r.get("prediction_month", "")),
            f"{float(r['predicted_spend']):,.2f}" if r.get("predicted_spend") else "-",
            str(r.get("run_id", ""))[:18],
            str(r.get("predicted_at", ""))[:19],
        )
    console.print(table)
    console.print(f"[dim]Showing {min(len(rows), limit)} row(s).[/dim]")


@app.command("export")
def export_predictions(
    year: Optional[int]  = typer.Option(None, "--year",  "-y"),
    month: Optional[int] = typer.Option(None, "--month", "-m"),
    output: str = typer.Option(
        "reports/predictions/export.csv",
        "--output", "-o",
        help="Output CSV path.",
    ),
) -> None:
    """Export predictions from MySQL to a CSV file."""
    cfg = _load_config()
    from src.database.connection import create_engine_from_config
    from src.prediction.exporter import PredictionExporter
    from src.prediction.store import PredictionStore
    import pandas as pd

    engine = create_engine_from_config(cfg.database)
    store = PredictionStore(engine)

    if year and month:
        rows = store.get_by_month(year, month)
    else:
        rows = store.list_predictions(limit=10_000)

    if not rows:
        console.print("[yellow]No predictions found to export.[/yellow]")
        return

    df = pd.DataFrame(rows)
    exporter = PredictionExporter(report_dir=Path(output).parent)
    path = exporter.export_dataframe(df, filename=Path(output).name)
    console.print(f"[green]Exported {len(df)} rows -> {path}[/green]")
