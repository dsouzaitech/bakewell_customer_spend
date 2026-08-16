"""
src.eda.runner
==============
EDA orchestrator — runs all nine analysis modules in sequence and writes a
master summary report.

The runner is the single entry point for the CLI command ``bakewell eda run``.
It manages:
- Establishing a database session.
- Calling each module's ``run(db, figures_dir, metrics_dir)`` function.
- Collecting :class:`~src.eda.base.EDAResult` objects.
- Printing a Rich progress table to stdout.
- Writing ``reports/metrics/eda/eda_summary.json`` with aggregated stats.

Usage (programmatic)
--------------------
    from database.session import SessionLocal
    from src.eda.runner import EDARunner

    with SessionLocal() as db:
        runner = EDARunner(db, output_dir="reports")
        summary = runner.run_all()
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from sqlalchemy.orm import Session

from src.eda import (
    correlation,
    customer_segments,
    distributions,
    duplicates,
    missing_values,
    outliers,
    product_category,
    regional,
    revenue,
)
from src.eda.base import EDAResult
from src.utils.logging import get_logger

logger = get_logger(__name__)
console = Console()

# Module registry — (display_name, module)
_MODULES = [
    ("Missing Values",       missing_values),
    ("Duplicates",           duplicates),
    ("Customer Segments",    customer_segments),
    ("Revenue Analysis",     revenue),
    ("Regional Analysis",    regional),
    ("Product Categories",   product_category),
    ("Correlation Matrix",   correlation),
    ("Outlier Detection",    outliers),
    ("Distributions",        distributions),
]


@dataclass
class EDASummary:
    """Aggregated summary across all EDA modules."""

    total_modules: int = 0
    successful: int = 0
    failed: int = 0
    skipped: int = 0
    total_figures: int = 0
    total_duration_seconds: float = 0.0
    modules: list[dict[str, Any]] = field(default_factory=list)
    output_dir: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EDARunner:
    """
    Orchestrates all EDA analysis modules.

    Parameters
    ----------
    db:
        Active SQLAlchemy session.
    output_dir:
        Root output directory.  Figures go to ``<output_dir>/figures/eda/``,
        metrics to ``<output_dir>/metrics/eda/``.
    modules:
        Optional subset of module names to run.  If ``None``, all modules run.
        Valid names: ``missing_values``, ``duplicates``, ``customer_segments``,
        ``revenue``, ``regional``, ``product_category``, ``correlation``,
        ``outliers``, ``distributions``.
    """

    def __init__(
        self,
        db: Session,
        output_dir: Path | str = "reports",
        modules: list[str] | None = None,
    ) -> None:
        self.db = db
        self.output_dir = Path(output_dir)
        self.figures_dir = self.output_dir / "figures" / "eda"
        self.metrics_dir = self.output_dir / "metrics" / "eda"
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.module_filter = modules  # None = run all

    def run_all(self) -> EDASummary:
        """
        Execute all (or selected) EDA modules and return an :class:`EDASummary`.

        Prints a live Rich progress bar and a final results table.

        Returns
        -------
        EDASummary
            Aggregated run statistics.
        """
        summary = EDASummary(
            total_modules=len(_MODULES),
            output_dir=str(self.output_dir.resolve()),
        )

        console.print(Panel.fit(
            "[bold cyan]Bakewell EDA Pipeline[/bold cyan]\n"
            f"Output → [green]{self.output_dir.resolve()}[/green]",
            border_style="cyan",
        ))

        results: list[EDAResult] = []
        global_start = time.perf_counter()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
            transient=False,
        ) as progress:
            task = progress.add_task("[cyan]Running EDA…", total=len(_MODULES))

            for display_name, module in _MODULES:
                mod_name = module.__name__.split(".")[-1]

                # Apply module filter
                if self.module_filter and mod_name not in self.module_filter:
                    summary.skipped += 1
                    progress.advance(task)
                    continue

                progress.update(task, description=f"[cyan]{display_name}…")
                t0 = time.perf_counter()

                try:
                    result: EDAResult = module.run(
                        db=self.db,
                        figures_dir=self.figures_dir,
                        metrics_dir=self.metrics_dir,
                    )
                except Exception as exc:  # noqa: BLE001
                    result = EDAResult(module=mod_name, error=str(exc))
                    logger.exception("EDA module {m} crashed: {e}", m=mod_name, e=exc)

                elapsed = time.perf_counter() - t0
                results.append(result)

                if result.success:
                    summary.successful += 1
                else:
                    summary.failed += 1
                summary.total_figures += len(result.figures)

                summary.modules.append({
                    "module": mod_name,
                    "display_name": display_name,
                    "success": result.success,
                    "figures": len(result.figures),
                    "warnings": len(result.warnings),
                    "error": result.error,
                    "duration_s": round(elapsed, 2),
                })
                progress.advance(task)

        summary.total_duration_seconds = round(time.perf_counter() - global_start, 2)
        summary.total_modules = len(_MODULES)

        self._print_results_table(summary)
        self._save_summary(summary)

        return summary

    # ── Private helpers ───────────────────────────────────────────────────────

    def _print_results_table(self, summary: EDASummary) -> None:
        """Print a Rich table summarising the EDA run."""
        table = Table(title="EDA Run Summary", show_header=True, header_style="bold cyan")
        table.add_column("Module",       style="cyan",  min_width=22)
        table.add_column("Status",       justify="center", min_width=10)
        table.add_column("Figures",      justify="right", min_width=8)
        table.add_column("Warnings",     justify="right", min_width=9)
        table.add_column("Duration (s)", justify="right", min_width=12)

        for m in summary.modules:
            status = "[bold green]✓ OK[/bold green]" if m["success"] else "[bold red]✗ FAIL[/bold red]"
            warn   = f"[yellow]{m['warnings']}[/yellow]" if m["warnings"] else "0"
            table.add_row(
                m["display_name"],
                status,
                str(m["figures"]),
                warn,
                str(m["duration_s"]),
            )

        console.print(table)
        console.print(
            f"\n[bold]Total:[/bold] {summary.successful} succeeded, "
            f"{summary.failed} failed, {summary.skipped} skipped — "
            f"{summary.total_figures} figures saved in {summary.total_duration_seconds}s\n"
            f"[dim]Reports → {self.output_dir.resolve()}[/dim]"
        )

    def _save_summary(self, summary: EDASummary) -> None:
        """Write the master EDA summary JSON."""
        path = self.metrics_dir / "eda_summary.json"

        def _default(obj: Any) -> Any:
            import numpy as np
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            return str(obj)

        with path.open("w") as fh:
            json.dump(summary.to_dict(), fh, indent=2, default=_default)
        logger.info("EDA summary saved: {p}", p=path)
