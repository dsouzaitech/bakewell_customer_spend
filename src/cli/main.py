"""
src.cli.main
============
Root Typer application -- the bakewell CLI entry-point.

All sub-command groups are registered here. The CLI is installed as a script
via the [project.scripts] table in pyproject.toml and invoked with::

    uv run bakewell --help

or (after uv sync)::

    bakewell --help
"""

from __future__ import annotations

import typer
from rich.console import Console

from src.cli.commands import dashboard, data, db, eda, evaluate, features, predict, train, tune
from src.utils.logging import configure_logging

configure_logging()

console = Console()

app = typer.Typer(
    name="bakewell",
    help=(
        "[bold cyan]Bakewell Customer Spend Intelligence Platform[/bold cyan]\n\n"
        "CLI for data management, EDA, feature engineering, model training, HPO, evaluation, and production predictions."
    ),
    rich_markup_mode="rich",
    no_args_is_help=True,
)

# Register sub-command groups
app.add_typer(db.app,           name="db")
app.add_typer(data.app,         name="data")
app.add_typer(eda.app,          name="eda")
app.add_typer(features.app,     name="feature-engineering")
app.add_typer(train.app,        name="train")
app.add_typer(tune.app,         name="tune")
app.add_typer(evaluate.app,     name="evaluate")
app.add_typer(predict.app,      name="predict")
app.add_typer(dashboard.app,    name="dashboard")


def _version_callback(value: bool) -> None:
    if value:
        console.print("[bold cyan]bakewell[/bold cyan] v0.1.0")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(  # noqa: FBT001
        False,
        "--version",
        "-v",
        help="Show application version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """Bakewell CLI root callback."""


if __name__ == "__main__":
    app()
