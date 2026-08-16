"""
src.cli.commands.data
=====================
Typer sub-commands for data management tasks.

Commands
--------
data list-files     — List files in a data subdirectory.
data validate       — Validate a dataset file against basic quality checks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from src.data.loader import DataLoader

console = Console()
app = typer.Typer(name="data", help="Data management commands.")


@app.command("list-files")
def list_files(
    subdir: Annotated[
        str,
        typer.Argument(help="Subdirectory to list: raw | processed | synthetic"),
    ] = "raw",
    base_dir: Annotated[
        str,
        typer.Option("--base-dir", help="Root data directory."),
    ] = "data",
) -> None:
    """List all files in the specified data subdirectory."""
    loader = DataLoader(base_dir=base_dir)
    files = loader.list_files(subdir=subdir)  # type: ignore[arg-type]

    if not files:
        console.print(f"[yellow]No files found in data/{subdir}.[/yellow]")
        return

    table = Table(title=f"Files in data/{subdir}", show_header=True)
    table.add_column("Filename", style="cyan")
    table.add_column("Size")
    table.add_column("Modified")

    import datetime

    for f in files:
        stat = f.stat()
        size_kb = stat.st_size / 1024
        modified = datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
        table.add_row(f.name, f"{size_kb:.1f} KB", modified)

    console.print(table)
