"""
src.cli.commands.features
==========================
Typer sub-command group for Phase 4 feature engineering.

Commands
--------
uv run main.py feature-engineering run
    Run the full pipeline for a given as-of date.

uv run main.py feature-engineering run --as-of-date 2024-06-01
    Run for a specific historical date (back-fill mode).

uv run main.py feature-engineering run --no-selection
    Skip variance/correlation feature selection.

uv run main.py feature-engineering run --scaling minmax
    Use MinMax scaler instead of RobustScaler.

uv run main.py feature-engineering info
    Show what transformers are registered and what features they produce.
"""

from __future__ import annotations

import sys
from datetime import date
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from src.utils.logging import get_logger

app = typer.Typer(
    name="feature-engineering",
    help="Feature engineering pipeline — compute, persist, and inspect features.",
    no_args_is_help=True,
)
console = Console()
logger = get_logger(__name__)


@app.command("run")
def run(
    as_of_date: Optional[str] = typer.Option(
        None,
        "--as-of-date",
        "-d",
        help="ISO date (YYYY-MM-DD) for point-in-time features. Defaults to today.",
        show_default=True,
    ),
    scaling: str = typer.Option(
        "robust",
        "--scaling",
        "-s",
        help="Scaling strategy: robust | standard | minmax",
    ),
    no_selection: bool = typer.Option(
        False,
        "--no-selection",
        help="Disable variance/correlation feature selection.",
    ),
    parquet_dir: str = typer.Option(
        "data/processed",
        "--parquet-dir",
        "-o",
        help="Directory for Parquet output.",
    ),
    strict_leakage: bool = typer.Option(
        True,
        "--strict-leakage/--no-strict-leakage",
        help="Raise on data-leakage violations (default: True).",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Run pipeline but skip MySQL upsert and Parquet write.",
    ),
) -> None:
    """Run the feature engineering pipeline and persist results."""
    # ── Parse as_of_date ──────────────────────────────────────────────────────
    if as_of_date:
        try:
            obs_date = date.fromisoformat(as_of_date)
        except ValueError:
            console.print(f"[red]Invalid date format: {as_of_date!r} — use YYYY-MM-DD.[/red]")
            raise typer.Exit(1)
    else:
        obs_date = date.today()

    console.rule(f"[bold cyan]Bakewell Feature Engineering — as_of_date={obs_date}[/bold cyan]")

    # ── Lazy imports (avoids loading SQLAlchemy/pandas at CLI startup) ─────────
    try:
        from database.database import engine  # type: ignore[import]
    except Exception as exc:
        console.print(f"[red]Failed to connect to database: {exc}[/red]")
        raise typer.Exit(1)

    from src.features.pipeline import FeatureEngineeringPipeline
    from src.features.store import FeatureStore

    pipeline = FeatureEngineeringPipeline(
        engine=engine,
        scaling_strategy=scaling,
        run_selection=not no_selection,
        strict_leakage=strict_leakage,
        output_dir=parquet_dir,
    )

    # ── Run pipeline ──────────────────────────────────────────────────────────
    try:
        matrix = pipeline.run(as_of_date=obs_date)
    except Exception as exc:
        console.print(f"[red]Pipeline failed: {exc}[/red]")
        logger.exception("Feature engineering pipeline error")
        raise typer.Exit(1)

    if matrix.df.empty:
        console.print("[yellow]Pipeline produced an empty feature matrix. Check your data.[/yellow]")
        raise typer.Exit(0)

    console.print(f"\n[green]{matrix.summary()}[/green]")

    if matrix.warnings:
        console.print("\n[yellow]Warnings:[/yellow]")
        for w in matrix.warnings:
            console.print(f"  • {w}")

    # ── Persist ───────────────────────────────────────────────────────────────
    if dry_run:
        console.print("\n[dim]Dry run — skipping MySQL upsert and Parquet write.[/dim]")
        raise typer.Exit(0)

    store = FeatureStore(engine=engine, parquet_dir=parquet_dir)
    try:
        result = store.save(matrix)
        console.print(
            f"\n[green]✓ Upserted {result['rows_upserted']} rows to MySQL "
            f"customer_features table.[/green]"
        )
        console.print(f"[green]✓ Parquet saved → {result['parquet_path']}[/green]")
    except Exception as exc:
        console.print(f"[red]Persistence failed: {exc}[/red]")
        logger.exception("FeatureStore.save() error")
        raise typer.Exit(1)


@app.command("info")
def info() -> None:
    """Show registered transformers and the features each produces."""
    from src.features.transformers import (
        CategoricalEncodingTransformer,
        CustomerLifetimeTransformer,
        GrowthRateTransformer,
        LagFeatureTransformer,
        PurchaseIntervalTransformer,
        PurchaseVelocityTransformer,
        RFMTransformer,
        RollingSpendTransformer,
        TemporalBehaviourTransformer,
    )
    from src.features.transformers.scaling import ScalingTransformer

    transformers = [
        RFMTransformer(),
        RollingSpendTransformer(),
        LagFeatureTransformer(),
        GrowthRateTransformer(),
        CustomerLifetimeTransformer(),
        PurchaseIntervalTransformer(),
        PurchaseVelocityTransformer(),
        TemporalBehaviourTransformer(),
        CategoricalEncodingTransformer(),
    ]

    total_features = 0
    for t in transformers:
        table = Table(
            title=f"[bold]{t.name}[/bold]",
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("#", style="dim", width=4)
        table.add_column("Feature", style="cyan")

        for i, feat in enumerate(t.feature_names, 1):
            table.add_row(str(i), feat)
        total_features += len(t.feature_names)
        console.print(table)
        console.print()

    console.print(
        f"[bold green]Total features across {len(transformers)} transformers: "
        f"{total_features}[/bold green]"
    )
    console.print(
        "[dim]+ Scaling (RobustScaler by default) and optional feature selection "
        "applied after merge.[/dim]"
    )
