"""
src.cli.commands.train
=======================
Typer sub-command group for Phase 5 model training.

Commands
--------
uv run main.py train run
    Train all 10 regression models with default settings.

uv run main.py train run --model XGBoost --model LightGBM
    Train specific models only.

uv run main.py train run --folds 10 --horizon 90 --seed 0
    Custom CV folds, forward-spend horizon, random seed.

uv run main.py train run --dry-run
    Full pipeline without writing to MySQL or models/.

uv run main.py train list
    Show all available models in the registry.

uv run main.py train history
    Show recent training runs from MySQL training_metrics table.

uv run main.py train show --run-id <run_id>
    Show detailed metrics for a specific run.
"""

from __future__ import annotations

from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from src.utils.logging import get_logger

app = typer.Typer(
    name="train",
    help="Model training pipeline — train, evaluate, and compare regression models.",
    no_args_is_help=True,
)
console = Console()
logger = get_logger(__name__)


@app.command("run")
def run(
    model: Optional[list[str]] = typer.Option(
        None,
        "--model", "-m",
        help="Model name(s) to train. Repeat for multiple. Default: all 10.",
    ),
    folds: int = typer.Option(
        5,
        "--folds", "-k",
        help="Number of cross-validation folds.",
        min=2, max=20,
    ),
    horizon: int = typer.Option(
        90,
        "--horizon",
        help="Days after feature_date used as the regression target window.",
        min=7,
    ),
    test_size: float = typer.Option(
        0.2,
        "--test-size",
        help="Fraction of data held out as test set.",
        min=0.05, max=0.5,
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        help="Random seed for reproducibility.",
    ),
    model_dir: str = typer.Option(
        "models",
        "--model-dir",
        help="Directory for joblib model artefacts.",
    ),
    parquet: Optional[str] = typer.Option(
        None,
        "--parquet",
        help="Path to Phase 4 Parquet file for additional features.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Train but skip MySQL INSERT and joblib serialization.",
    ),
) -> None:
    """Train regression models on customer_features data from MySQL."""
    # ── Import and connect ─────────────────────────────────────────────────────
    try:
        from database.database import engine  # type: ignore[import]
    except Exception as exc:
        console.print(f"[red]Database connection failed: {exc}[/red]")
        raise typer.Exit(1)

    from src.training.runner import TrainingRunner

    runner = TrainingRunner(
        engine=engine,
        n_folds=folds,
        horizon_days=horizon,
        test_size=test_size,
        random_state=seed,
        model_dir=model_dir,
        parquet_path=parquet,
    )

    model_names: Optional[list[str]] = list(model) if model else None

    try:
        summary = runner.run(model_names=model_names, dry_run=dry_run)
    except ValueError as exc:
        console.print(f"\n[red]Error: {exc}[/red]")
        console.print(
            "[yellow]Hint: Run 'uv run main.py feature-engineering run' first to "
            "populate the customer_features table.[/yellow]"
        )
        raise typer.Exit(1)
    except Exception as exc:
        console.print(f"\n[red]Training failed: {exc}[/red]")
        logger.exception("Training runner error")
        raise typer.Exit(1)

    if summary.best:
        raise typer.Exit(0)


@app.command("list")
def list_models() -> None:
    """List all available regression models in the registry."""
    from src.training.models import ModelRegistry

    table = Table(
        title="[bold cyan]Available Models — Bakewell Registry[/bold cyan]",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("#", style="dim", width=4)
    table.add_column("Model Name", style="cyan", min_width=22)
    table.add_column("Algorithm", style="green")
    table.add_column("Early Stopping", justify="center")
    table.add_column("Type", style="dim")

    for i, spec in enumerate(ModelRegistry.all(), start=1):
        table.add_row(
            str(i),
            spec.name,
            spec.algorithm,
            "✓" if spec.early_stopping else "—",
            "regression",
        )

    console.print(table)
    console.print(
        f"\n[dim]Train with: uv run main.py train run --model <name>[/dim]"
    )


@app.command("history")
def history(
    limit: int = typer.Option(
        20,
        "--limit", "-n",
        help="Number of recent runs to display.",
    ),
) -> None:
    """Show recent training runs from the training_metrics MySQL table."""
    try:
        from database.database import engine  # type: ignore[import]
    except Exception as exc:
        console.print(f"[red]Database connection failed: {exc}[/red]")
        raise typer.Exit(1)

    from sqlalchemy import text

    query = text("""
        SELECT
            run_id,
            model_name,
            algorithm,
            n_train_samples,
            n_features,
            rmse_train,
            rmse_val,
            r2_train,
            r2_val,
            training_duration_s,
            created_at
        FROM training_metrics
        ORDER BY created_at DESC
        LIMIT :limit
    """)

    import pandas as pd
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"limit": limit})

    if df.empty:
        console.print("[yellow]No training runs found in training_metrics.[/yellow]")
        console.print("[dim]Run: uv run main.py train run[/dim]")
        return

    table = Table(
        title=f"[bold cyan]Training History (last {len(df)} runs)[/bold cyan]",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Run ID", style="dim", no_wrap=True, max_width=30)
    table.add_column("Model", style="cyan")
    table.add_column("Samples", justify="right")
    table.add_column("Features", justify="right")
    table.add_column("RMSE Train", justify="right")
    table.add_column("RMSE Val", justify="right")
    table.add_column("R² Val", justify="right")
    table.add_column("Time(s)", justify="right")
    table.add_column("Created", style="dim", no_wrap=True)

    for _, row in df.iterrows():
        table.add_row(
            str(row["run_id"])[-30:],
            str(row["model_name"]),
            str(row["n_train_samples"]),
            str(row["n_features"]),
            f"{row['rmse_train']:.4f}" if row["rmse_train"] is not None else "—",
            f"{row['rmse_val']:.4f}" if row["rmse_val"] is not None else "—",
            f"{row['r2_val']:.4f}" if row["r2_val"] is not None else "—",
            f"{row['training_duration_s']:.1f}" if row["training_duration_s"] is not None else "—",
            str(row["created_at"])[:19],
        )

    console.print(table)


@app.command("show")
def show(
    run_id: str = typer.Argument(..., help="run_id from training_metrics to inspect."),
) -> None:
    """Show detailed metrics and hyperparameters for a specific training run."""
    try:
        from database.database import engine  # type: ignore[import]
    except Exception as exc:
        console.print(f"[red]Database connection failed: {exc}[/red]")
        raise typer.Exit(1)

    from sqlalchemy import text
    import json

    query = text("SELECT * FROM training_metrics WHERE run_id = :run_id")
    import pandas as pd
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"run_id": run_id})

    if df.empty:
        console.print(f"[red]No run found with run_id: {run_id}[/red]")
        raise typer.Exit(1)

    row = df.iloc[0]

    console.rule(f"[bold cyan]Run: {run_id}[/bold cyan]")
    table = Table(show_header=False)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value", style="white")

    skip = {"hyperparameters", "notes"}
    for col in df.columns:
        if col in skip:
            continue
        val = row[col]
        if val is not None:
            table.add_row(col, str(val))
    console.print(table)

    # CV notes
    if row.get("notes"):
        try:
            cv_stats = json.loads(row["notes"])
            console.print("\n[bold]Cross-Validation Statistics:[/bold]")
            cv_table = Table(show_header=False)
            cv_table.add_column("Metric", style="cyan")
            cv_table.add_column("Value", style="green")
            for k, v in cv_stats.items():
                cv_table.add_row(k, str(round(v, 6) if isinstance(v, float) else v))
            console.print(cv_table)
        except Exception:
            pass

    # Hyperparameters
    if row.get("hyperparameters"):
        try:
            hp = json.loads(row["hyperparameters"])
            console.print("\n[bold]Hyperparameters:[/bold]")
            hp_table = Table(show_header=False)
            hp_table.add_column("Parameter", style="cyan")
            hp_table.add_column("Value", style="white")
            for k, v in hp.items():
                hp_table.add_row(k, str(v))
            console.print(hp_table)
        except Exception:
            pass
