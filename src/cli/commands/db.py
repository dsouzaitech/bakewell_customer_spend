"""
src.cli.commands.db
===================
Typer sub-commands for database management tasks.

Commands
--------
db ping         — Check database connectivity.
db info         — Print connection details (no password).
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from database.database import get_settings, ping_database

console = Console()
app = typer.Typer(name="db", help="Database management commands.")


@app.command("ping")
def ping() -> None:
    """Check whether the database is reachable."""
    if ping_database():
        console.print("[bold green]✓ Database is reachable.[/bold green]")
    else:
        console.print("[bold red]✗ Database is UNREACHABLE. Check connection settings.[/bold red]")
        raise typer.Exit(code=1)


@app.command("info")
def info() -> None:
    """Display current database connection settings (password hidden)."""
    settings = get_settings()
    table = Table(title="Database Connection Settings", show_header=True)
    table.add_column("Setting", style="cyan")
    table.add_column("Value")
    table.add_row("Host", settings.host)
    table.add_row("Port", str(settings.port))
    table.add_row("Database", settings.name)
    table.add_row("User", settings.user)
    table.add_row("Password", "***" if settings.password else "(not set)")
    table.add_row("Pool size", str(settings.pool_size))
    table.add_row("Max overflow", str(settings.max_overflow))
    console.print(table)
