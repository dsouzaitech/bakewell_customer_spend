"""
src.cli.commands.eda
====================
Typer sub-commands for the EDA pipeline.

Commands
--------
eda run         Run all (or selected) EDA modules.
eda list        List available EDA modules.
eda open        Open the EDA output directory in the file explorer.

Usage
-----
    uv run main.py eda run
    uv run main.py eda run --module revenue --module outliers
    uv run main.py eda run --output-dir /tmp/eda_out
    uv run main.py eda list
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

console = Console()

app = typer.Typer(
    name="eda",
    help="Exploratory Data Analysis pipeline commands.",
    no_args_is_help=True,
)

# Valid module names (must match module.__name__.split('.')[-1])
_VALID_MODULES = [
    "missing_values",
    "duplicates",
    "customer_segments",
    "revenue",
    "regional",
    "product_category",
    "correlation",
    "outliers",
    "distributions",
]

_MODULE_DESCRIPTIONS = {
    "missing_values":    "Null-rate heatmap and per-column missing value report.",
    "duplicates":        "Duplicate key detection across customers, products, transactions.",
    "customer_segments": "RFM-based customer segmentation (scatter, treemap, pair plot).",
    "revenue":           "Monthly revenue trends, YoY comparison, rolling average.",
    "regional":          "Customer and revenue distribution by country (choropleth).",
    "product_category":  "Revenue and volume by product category and subcategory.",
    "correlation":       "Feature correlation heatmap and clustered correlation matrix.",
    "outliers":          "IQR + Z-score outlier detection on transaction amounts.",
    "distributions":     "Spend, AOV, frequency and inter-purchase distributions.",
}


@app.command("run")
def run_eda(
    module: Annotated[
        Optional[list[str]],
        typer.Option("--module", "-m", help="Run only the specified module(s). Repeat for multiple."),
    ] = None,
    output_dir: Annotated[
        str,
        typer.Option("--output-dir", "-o", help="Root output directory for reports."),
    ] = "reports",
    db_url: Annotated[
        Optional[str],
        typer.Option("--db-url", help="Override DATABASE_URL for this run."),
    ] = None,
) -> None:
    """
    Run the full EDA pipeline (or a selected subset of modules).

    Reads directly from MySQL and saves all figures + metric JSON files to
    the specified output directory.

    Examples
    --------
        # Run all modules
        uv run main.py eda run

        # Run only revenue and outlier modules
        uv run main.py eda run --module revenue --module outliers

        # Custom output directory
        uv run main.py eda run --output-dir /tmp/my_eda
    """
    # Validate module names
    if module:
        invalid = [m for m in module if m not in _VALID_MODULES]
        if invalid:
            console.print(f"[bold red]Unknown module(s): {', '.join(invalid)}[/bold red]")
            console.print(f"Valid modules: {', '.join(_VALID_MODULES)}")
            raise typer.Exit(code=1)

    # Override DATABASE_URL if provided
    if db_url:
        import os
        os.environ["DATABASE_URL"] = db_url

    # Late imports — avoid slowing down --help
    from database.database import ping_database
    from database.session import SessionLocal
    from src.eda.runner import EDARunner
    from src.utils.logging import configure_logging

    configure_logging()

    # Pre-flight DB check
    if not ping_database():
        console.print(
            "[bold red]✗ Cannot connect to the database.[/bold red]\n"
            "Check your .env file and ensure MySQL is running.",
        )
        raise typer.Exit(code=1)

    with SessionLocal() as db:
        runner = EDARunner(
            db=db,
            output_dir=Path(output_dir),
            modules=module or None,
        )
        summary = runner.run_all()

    if summary.failed > 0:
        raise typer.Exit(code=1)


@app.command("list")
def list_modules() -> None:
    """List all available EDA modules with descriptions."""
    table = Table(title="Available EDA Modules", show_header=True, header_style="bold cyan")
    table.add_column("Module",      style="cyan",  min_width=22)
    table.add_column("Description", min_width=55)

    for name in _VALID_MODULES:
        table.add_row(name, _MODULE_DESCRIPTIONS.get(name, ""))

    console.print(table)
    console.print(
        "\nRun a specific module:\n"
        "  [bold]uv run main.py eda run --module <name>[/bold]"
    )


@app.command("open")
def open_reports(
    output_dir: Annotated[
        str,
        typer.Option("--output-dir", "-o", help="Reports directory to open."),
    ] = "reports",
) -> None:
    """Open the EDA reports directory in the system file explorer."""
    path = Path(output_dir).resolve()
    if not path.exists():
        console.print(f"[yellow]Directory does not exist: {path}[/yellow]")
        raise typer.Exit(code=1)

    console.print(f"Opening [cyan]{path}[/cyan]…")
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", str(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Could not open directory: {exc}[/red]")
