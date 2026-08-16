"""
src.cli.commands.tune
======================
Typer sub-command group for Phase 6 hyperparameter optimisation.

Commands
--------
uv run main.py tune run
    Run Optuna HPO for all tunable models (RF, XGBoost, LightGBM, CatBoost).

uv run main.py tune run --model xgboost --model lightgbm
    Tune specific models only.

uv run main.py tune run --trials 100 --folds 5 --timeout 3600
    100 trials per model, 5-fold CV, 1-hour wall-clock budget.

uv run main.py tune run --no-register
    Skip MLflow Model Registry registration.

uv run main.py tune list
    Show recent tuning runs from MySQL tuning_results table.

uv run main.py tune best --model xgboost
    Show the best hyperparameters for a given model.

uv run main.py tune mlflow-ui
    Launch the MLflow UI pointing at the local SQLite backend.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from src.tuning.search_spaces import ALL_TUNABLE_MODELS
from src.utils.logging import get_logger

app = typer.Typer(
    name="tune",
    help="Hyperparameter optimisation with Optuna + MLflow experiment tracking.",
    no_args_is_help=True,
)
console = Console()
logger = get_logger(__name__)


@app.command("run")
def run(
    model: Optional[list[str]] = typer.Option(
        None,
        "--model", "-m",
        help=(
            "Model(s) to tune. Repeat for multiple. "
            f"Choices: {ALL_TUNABLE_MODELS}. Default: all."
        ),
    ),
    trials: int = typer.Option(
        50,
        "--trials", "-n",
        help="Number of Optuna trials per model.",
        min=1,
    ),
    folds: int = typer.Option(
        5,
        "--folds", "-k",
        help="Cross-validation folds per trial.",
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
    timeout: Optional[float] = typer.Option(
        None,
        "--timeout",
        help="Wall-clock time budget in seconds per model (None = unlimited).",
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        help="Random seed for reproducibility.",
    ),
    no_register: bool = typer.Option(
        False,
        "--no-register",
        help="Skip MLflow Model Registry registration.",
    ),
    model_dir: str = typer.Option(
        "models",
        "--model-dir",
        help="Directory for joblib model serialization.",
    ),
    tracking_uri: Optional[str] = typer.Option(
        None,
        "--tracking-uri",
        help="MLflow tracking URI. Overrides config/mlflow.yaml.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Run the tuning loop but skip MySQL INSERT and model registration.",
    ),
) -> None:
    """
    Run Optuna hyperparameter optimisation for one or more models.

    Launches one Optuna study per model. Each study opens a parent MLflow run
    containing all trial child runs. Best model is re-trained, logged as an
    artifact, and registered in the MLflow Model Registry.

    Tuning results are persisted to MySQL ``tuning_results`` after each study.
    """
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from src.database.connection import create_engine_from_config
    from src.mlflow.mlflow_manager import MLflowConfig, MLflowManager
    from src.training.data import TrainingDataLoader
    from src.tuning.optimizer import HyperparameterOptimizer
    from src.tuning.store import TuningStore

    # Resolve model list
    model_names: list[str] = model or list(ALL_TUNABLE_MODELS)
    invalid = [m for m in model_names if m not in ALL_TUNABLE_MODELS]
    if invalid:
        console.print(
            f"[red]Unknown model(s): {invalid}. "
            f"Valid choices: {ALL_TUNABLE_MODELS}[/red]"
        )
        raise typer.Exit(1)

    console.rule("[bold cyan]Bakewell HPO Pipeline -- Phase 6[/bold cyan]")
    console.print(
        f"[dim]Models: {model_names} | Trials: {trials} | Folds: {folds} | "
        f"Horizon: {horizon}d | Seed: {seed}[/dim]\n"
    )

    # Config
    with initialize_config_dir(
        config_dir=str(
            __import__("pathlib").Path(__file__).resolve().parents[3] / "config"
        ),
        version_base="1.3",
    ):
        cfg = compose(config_name="config")

    # Database engine
    engine = create_engine_from_config(cfg.database)

    # MLflow manager
    mlflow_cfg = MLflowConfig.from_hydra(cfg.mlflow)
    if tracking_uri:
        mlflow_cfg.tracking_uri = tracking_uri
    mlflow_manager = MLflowManager(mlflow_cfg)
    mlflow_manager.initialize()

    # Load dataset once; reused across all models
    console.print("[dim]Loading training dataset...[/dim]")
    loader = TrainingDataLoader(
        engine=engine,
        horizon_days=horizon,
        test_size=test_size,
        random_state=seed,
    )
    dataset = loader.load()
    console.print(f"[green]Dataset ready -- {dataset.summary()}[/green]\n")

    tuning_store = TuningStore(engine, model_version=cfg.project.version)

    # Run studies sequentially
    for model_name in model_names:
        console.print(f"[cyan]Tuning {model_name}...[/cyan]")
        optimizer = HyperparameterOptimizer(
            model_name=model_name,
            dataset=dataset,
            mlflow_manager=mlflow_manager,
            n_trials=trials,
            n_folds=folds,
            timeout_s=timeout,
            random_state=seed,
            register_model=(not no_register),
        )

        try:
            summary = optimizer.run()
        except Exception as exc:
            logger.exception("[CLI tune] %s failed: %s", model_name, exc)
            console.print(f"[red]ERROR: {model_name} -- {exc}[/red]")
            continue

        # Persist to MySQL
        if not dry_run:
            try:
                tuning_store.save(summary)
            except Exception as exc:
                logger.warning("[CLI tune] MySQL save failed: %s", exc)
                console.print(f"[yellow]Warning: MySQL save failed for {model_name}: {exc}[/yellow]")

        console.print(
            f"[green]Done: {model_name} | "
            f"Best CV RMSE = {summary.best_cv_rmse:.4f} "
            f"(trial #{summary.best_trial_number} / {summary.n_trials})[/green]"
        )
        if summary.registered_model_version:
            console.print(
                f"  [dim]Registered model version: {summary.registered_model_version}[/dim]"
            )

    console.print("\n[bold green]HPO complete.[/bold green]")
    if not dry_run:
        console.print(
            "[dim]View results: uv run main.py tune list[/dim]\n"
            "[dim]MLflow UI:     uv run main.py tune mlflow-ui[/dim]"
        )


@app.command("list")
def list_studies(
    model: Optional[str] = typer.Option(
        None,
        "--model", "-m",
        help="Filter by model name.",
    ),
    limit: int = typer.Option(
        20,
        "--limit", "-n",
        help="Maximum rows to display.",
    ),
) -> None:
    """Show recent tuning runs from MySQL tuning_results."""
    from hydra import compose, initialize_config_dir
    from src.database.connection import create_engine_from_config
    from src.tuning.store import TuningStore

    with initialize_config_dir(
        config_dir=str(
            __import__("pathlib").Path(__file__).resolve().parents[3] / "config"
        ),
        version_base="1.3",
    ):
        cfg = compose(config_name="config")

    engine = create_engine_from_config(cfg.database)
    store = TuningStore(engine)

    rows = store.list_studies(limit=limit)
    if model:
        rows = [r for r in rows if r.get("model_name") == model]

    if not rows:
        console.print("[yellow]No tuning results found.[/yellow]")
        return

    table = Table(
        title="[bold cyan]Tuning Results[/bold cyan]",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("ID", style="dim", justify="right", width=5)
    table.add_column("Study Name", min_width=30)
    table.add_column("Model", style="cyan", width=16)
    table.add_column("Trials", justify="right")
    table.add_column("CV RMSE", justify="right")
    table.add_column("CV R2", justify="right")
    table.add_column("Duration(s)", justify="right")
    table.add_column("MLflow Run", style="dim", max_width=12)

    for r in rows:
        run_id_short = (str(r.get("mlflow_run_id") or "")[:8]) or "-"
        table.add_row(
            str(r.get("id", "")),
            str(r.get("study_name", "")),
            str(r.get("model_name", "")),
            str(r.get("n_trials", "")),
            f"{float(r['cv_rmse']):.4f}" if r.get("cv_rmse") else "-",
            f"{float(r['cv_r2']):.4f}" if r.get("cv_r2") else "-",
            f"{float(r['training_duration_s']):.0f}" if r.get("training_duration_s") else "-",
            run_id_short,
        )
    console.print(table)


@app.command("best")
def best(
    model: str = typer.Argument(..., help="Model name (e.g. xgboost)"),
) -> None:
    """Show the best hyperparameters for a given model."""
    from hydra import compose, initialize_config_dir
    from src.database.connection import create_engine_from_config
    from src.tuning.store import TuningStore

    with initialize_config_dir(
        config_dir=str(
            __import__("pathlib").Path(__file__).resolve().parents[3] / "config"
        ),
        version_base="1.3",
    ):
        cfg = compose(config_name="config")

    engine = create_engine_from_config(cfg.database)
    store = TuningStore(engine)

    row = store.get_best(model)
    if not row:
        console.print(f"[yellow]No tuning results for model: {model}[/yellow]")
        return

    console.print(f"\n[bold cyan]Best hyperparameters for {model}[/bold cyan]")
    console.print(f"Study:     {row.get('study_name')}")
    console.print(f"CV RMSE:   {row.get('cv_rmse')}")
    console.print(f"CV MAE:    {row.get('cv_mae')}")
    console.print(f"CV R2:     {row.get('cv_r2')}")
    console.print(f"Trials:    {row.get('n_trials')} (best: #{row.get('best_trial_number')})")
    console.print(f"MLflow ID: {row.get('mlflow_run_id')}")
    console.print("\n[bold]Hyperparameters:[/bold]")
    params = json.loads(row.get("hyperparameters") or "{}")
    for k, v in sorted(params.items()):
        console.print(f"  {k}: {v}")


@app.command("mlflow-ui")
def mlflow_ui(
    port: int = typer.Option(5000, "--port", "-p", help="UI port."),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    tracking_uri: str = typer.Option(
        "sqlite:///mlruns/mlflow.db",
        "--tracking-uri",
        help="MLflow backend store URI.",
    ),
) -> None:
    """Launch the MLflow UI pointing at the local SQLite backend."""
    console.print(
        f"[cyan]Starting MLflow UI at http://{host}:{port} "
        f"(backend: {tracking_uri})[/cyan]"
    )
    try:
        subprocess.run(
            [
                sys.executable, "-m", "mlflow", "ui",
                "--backend-store-uri", tracking_uri,
                "--host", host,
                "--port", str(port),
            ],
            check=True,
        )
    except KeyboardInterrupt:
        console.print("\n[dim]MLflow UI stopped.[/dim]")
