"""
main.py -- Bakewell Customer Spend Intelligence Platform entry-point.

Usage::

    uv run main.py --help

    # Training
    uv run main.py train run
    uv run main.py train run --model XGBoost --model LightGBM
    uv run main.py train run --folds 10 --horizon 90 --seed 0
    uv run main.py train run --dry-run
    uv run main.py train list
    uv run main.py train history

    # Hyperparameter optimisation (Phase 6)
    uv run main.py tune run
    uv run main.py tune run --model xgboost --model lightgbm
    uv run main.py tune run --trials 100 --folds 5 --timeout 3600
    uv run main.py tune run --no-register
    uv run main.py tune list
    uv run main.py tune best xgboost
    uv run main.py tune mlflow-ui

    # Model evaluation (Phase 7)
    uv run main.py evaluate run
    uv run main.py evaluate run --model XGBoost --model LightGBM
    uv run main.py evaluate run --no-shap
    uv run main.py evaluate run --no-promote
    uv run main.py evaluate compare
    uv run main.py evaluate compare --metric r2
    uv run main.py evaluate register <mlflow_run_id>
    uv run main.py evaluate promote <version>

    # Feature engineering
    uv run main.py feature-engineering run
    uv run main.py feature-engineering run --as-of-date 2024-06-01
    uv run main.py feature-engineering info

    # EDA
    uv run main.py eda run
    uv run main.py eda run --module revenue
    uv run main.py eda list

    # Database
    uv run main.py db ping
    uv run main.py db info

    # Data
    uv run main.py data list-files raw

Thin proxy to src.cli.main -- all business logic lives there.
"""

from __future__ import annotations

from src.cli.main import app

if __name__ == "__main__":
    app()
