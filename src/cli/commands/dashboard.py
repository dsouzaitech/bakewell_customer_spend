"""
src.cli.commands.dashboard
===========================
Typer sub-command group for Phase 10 Business Analytics Dashboard.

Commands
--------
uv run main.py dashboard run
    Generate all dashboards (business + MLflow).
    Exports interactive HTML to reports/dashboards/{timestamp}/.

uv run main.py dashboard run --section revenue
    Generate only the Monthly Revenue section.

uv run main.py dashboard list
    List previously generated dashboard runs.

uv run main.py dashboard open
    Open the most recent dashboard in the default browser.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from src.utils.logging import get_logger

app = typer.Typer(
    name="dashboard",
    help=(
        "Business Analytics Dashboard — generate interactive Plotly HTML dashboards "
        "from MySQL data and MLflow experiments."
    ),
    no_args_is_help=True,
)
console = Console()
logger = get_logger(__name__)

_VALID_SECTIONS = {"revenue", "customer", "regional", "categories",
                   "forecast", "features", "mlflow", "all"}


def _load_config():
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[3] / "config"),
        version_base="1.3",
    ):
        return compose(config_name="config")


def _build_orchestrator(cfg, report_dir: str, offline: bool):
    from src.database.connection import create_engine_from_config
    from src.dashboard.orchestrator import DashboardOrchestrator
    from src.mlflow.mlflow_manager import MLflowConfig, MLflowManager

    engine = create_engine_from_config(cfg.database)
    mlflow_cfg = MLflowConfig.from_hydra(cfg.mlflow)
    mlflow_manager = MLflowManager(mlflow_cfg)
    mlflow_manager.initialize()

    return DashboardOrchestrator(
        engine=engine,
        mlflow_manager=mlflow_manager,
        report_dir=report_dir,
        include_plotlyjs=True if offline else "cdn",
    )


@app.command("run")
def run(
    section: Optional[str] = typer.Option(
        None,
        "--section", "-s",
        help=(
            "Generate a specific section only. "
            f"Choices: {', '.join(sorted(_VALID_SECTIONS))}. "
            "Default: all."
        ),
    ),
    report_dir: str = typer.Option(
        "reports/dashboards",
        "--report-dir", "-o",
        help="Output directory for HTML dashboards.",
    ),
    offline: bool = typer.Option(
        False,
        "--offline",
        help="Embed Plotly JS in the HTML (no CDN required, larger files).",
    ),
    open_browser: bool = typer.Option(
        False,
        "--open", "-b",
        help="Open the dashboard in the default browser after generation.",
    ),
) -> None:
    """
    Generate interactive HTML dashboards from MySQL + MLflow data.

    Exports:
        reports/dashboards/{timestamp}/dashboard.html  -- combined
        reports/dashboards/{timestamp}/revenue.html
        reports/dashboards/{timestamp}/customer_spend___segmentation.html
        ... (one per section)
    """
    if section and section not in _VALID_SECTIONS:
        console.print(f"[red]Unknown section '{section}'. "
                      f"Valid: {', '.join(sorted(_VALID_SECTIONS))}[/red]")
        raise typer.Exit(1)

    console.rule("[bold cyan]Bakewell Business Analytics Dashboard — Phase 10[/bold cyan]")

    cfg = _load_config()
    orchestrator = _build_orchestrator(cfg, report_dir, offline)

    with console.status("[bold green]Fetching data and building charts...[/bold green]"):
        summary = orchestrator.run()

    if summary.errors:
        console.print(f"\n[yellow]⚠  {len(summary.errors)} non-fatal warning(s):[/yellow]")
        for e in summary.errors[:5]:
            console.print(f"  [dim]• {e}[/dim]")

    console.print(f"\n[bold green]✓ Dashboard generated![/bold green]")
    console.print(
        f"  Sections built:  [cyan]{summary.sections_built}[/cyan]\n"
        f"  Figures built:   [cyan]{summary.figures_built}[/cyan]\n"
        f"  Generated at:    [dim]{summary.generated_at}[/dim]"
    )

    if summary.export_result:
        console.print(f"\n  [bold]Combined dashboard:[/bold] "
                      f"[underline]{summary.export_result.combined_html}[/underline]")
        console.print("\n  [bold]Section files:[/bold]")
        for title, path in summary.export_result.section_files.items():
            console.print(f"    [dim]{title:40s}[/dim] → {path.name}")

        if open_browser:
            import webbrowser
            webbrowser.open(summary.export_result.combined_html.as_uri())


@app.command("list")
def list_dashboards(
    report_dir: str = typer.Option("reports/dashboards", "--report-dir", "-d"),
    limit: int = typer.Option(10, "--limit", "-n"),
) -> None:
    """List previously generated dashboard runs."""
    base = Path(report_dir)
    if not base.exists():
        console.print(f"[yellow]No dashboards found in {base}[/yellow]")
        return

    runs = sorted(
        [d for d in base.iterdir() if d.is_dir()],
        key=lambda d: d.name, reverse=True,
    )[:limit]

    if not runs:
        console.print("[yellow]No dashboard runs found.[/yellow]")
        return

    table = Table(title="[bold cyan]Dashboard Runs[/bold cyan]",
                  show_header=True, header_style="bold magenta")
    table.add_column("Run ID",     style="cyan")
    table.add_column("Files",      justify="right")
    table.add_column("Combined",   style="dim")

    for run in runs:
        files = list(run.glob("*.html"))
        combined = run / "dashboard.html"
        table.add_row(
            run.name,
            str(len(files)),
            str(combined) if combined.exists() else "—",
        )
    console.print(table)


@app.command("open")
def open_dashboard(
    report_dir: str = typer.Option("reports/dashboards", "--report-dir", "-d"),
) -> None:
    """Open the most recent combined dashboard in the default browser."""
    import webbrowser

    base = Path(report_dir)
    runs = sorted(
        [d for d in base.iterdir() if d.is_dir()],
        key=lambda d: d.name, reverse=True,
    ) if base.exists() else []

    if not runs:
        console.print("[yellow]No dashboard runs found. Run 'uv run main.py dashboard run' first.[/yellow]")
        raise typer.Exit(1)

    combined = runs[0] / "dashboard.html"
    if not combined.exists():
        console.print(f"[red]Combined dashboard not found at {combined}[/red]")
        raise typer.Exit(1)

    webbrowser.open(combined.as_uri())
    console.print(f"[green]Opened:[/green] {combined}")
