# ==============================================================================
# Bakewell Customer Spend Intelligence Platform -- Makefile
# Requires: uv (https://github.com/astral-sh/uv)
# ==============================================================================

.DEFAULT_GOAL := help
.PHONY: help install install-dev sync clean lint format typecheck test test-cov \
        db-init db-migrate db-upgrade db-downgrade db-history db-current \
        eda eda-module eda-list eda-open \
        features features-backfill features-dry features-info \
        train train-model train-dry train-list train-history \
        api serve cli

GREEN  := \033[0;32m
YELLOW := \033[1;33m
RESET  := \033[0m

PROJECT_NAME := bakewell-customer-spend
PYTHON       := uv run python
UV           := uv

# ------------------------------------------------------------------------------
help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "$(GREEN)%-26s$(RESET) %s\n", $$1, $$2}'

# -- Environment ---------------------------------------------------------------
install:  ## Install production dependencies
	$(UV) sync --no-dev

install-dev:  ## Install all dependencies (including dev extras)
	$(UV) sync --all-extras

sync:  ## Sync environment to pyproject.toml
	$(UV) sync

# -- Code quality --------------------------------------------------------------
lint:  ## Run Ruff linter
	$(UV) run ruff check src tests

format:  ## Auto-format with Ruff
	$(UV) run ruff format src tests
	$(UV) run ruff check --fix src tests

typecheck:  ## Run MyPy type checker
	$(UV) run mypy src

# -- Tests ---------------------------------------------------------------------
test:  ## Run pytest (no coverage)
	$(UV) run pytest tests/ -v

test-cov:  ## Run pytest with coverage report
	$(UV) run pytest tests/ --cov=src --cov-report=term-missing --cov-report=html

# -- Database / Alembic --------------------------------------------------------
db-init:  ## Initialise Alembic (first-time setup -- already done)
	$(UV) run alembic init alembic

db-migrate:  ## Auto-generate a new migration (MSG="describe change")
	$(UV) run alembic revision --autogenerate -m "$(MSG)"

db-upgrade:  ## Apply all pending migrations
	$(UV) run alembic upgrade head

db-downgrade:  ## Roll back the last migration
	$(UV) run alembic downgrade -1

db-history:  ## Show migration history
	$(UV) run alembic history --verbose

db-current:  ## Show current migration revision
	$(UV) run alembic current

# -- EDA -----------------------------------------------------------------------
eda:  ## Run the full EDA pipeline (all 9 modules)
	$(UV) run main.py eda run

eda-module:  ## Run a single EDA module (MODULE=revenue)
	$(UV) run main.py eda run --module $(MODULE)

eda-list:  ## List available EDA modules
	$(UV) run main.py eda list

eda-open:  ## Open EDA reports directory
	$(UV) run main.py eda open

# -- Feature Engineering -------------------------------------------------------
features:  ## Run the full feature engineering pipeline (as of today)
	$(UV) run main.py feature-engineering run

features-backfill:  ## Run feature engineering for a specific date (DATE=2024-06-01)
	$(UV) run main.py feature-engineering run --as-of-date $(DATE)

features-dry:  ## Dry-run feature engineering (no MySQL write, no Parquet)
	$(UV) run main.py feature-engineering run --dry-run

features-info:  ## List all feature transformers and the features they produce
	$(UV) run main.py feature-engineering info

# -- Model Training ------------------------------------------------------------
train:  ## Train all 10 regression models (5-fold CV, default settings)
	$(UV) run main.py train run

train-model:  ## Train a specific model (MODEL=XGBoost)
	$(UV) run main.py train run --model $(MODEL)

train-dry:  ## Dry-run training (no MySQL write, no joblib save)
	$(UV) run main.py train run --dry-run

train-list:  ## List all available models in the registry
	$(UV) run main.py train list

train-history:  ## Show recent training runs from MySQL
	$(UV) run main.py train history

# -- API -----------------------------------------------------------------------
api:  ## Start FastAPI development server (with reload)
	$(UV) run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

serve:  ## Start FastAPI production server
	$(UV) run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 4

# -- CLI -----------------------------------------------------------------------
cli:  ## Show Bakewell CLI help
	$(UV) run bakewell --help

# -- Cleanup -------------------------------------------------------------------
clean:  ## Remove build artefacts, caches, coverage reports
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .coverage htmlcov .pytest_cache .ruff_cache .mypy_cache
	rm -rf dist build *.egg-info
	@echo "$(YELLOW)Cleaned.$(RESET)"

# -- Hyperparameter Optimisation (Phase 6) -------------------------------------
tune:  ## Run HPO for all tunable models (RF, XGBoost, LightGBM, CatBoost)
	$(UV) run main.py tune run

tune-model:  ## Tune a single model (MODEL=xgboost)
	$(UV) run main.py tune run --model $(MODEL)

tune-quick:  ## Quick HPO run (10 trials, useful for testing)
	$(UV) run main.py tune run --trials 10

tune-list:  ## Show recent tuning studies from MySQL
	$(UV) run main.py tune list

tune-best:  ## Show best hyperparameters for a model (MODEL=xgboost)
	$(UV) run main.py tune best $(MODEL)

mlflow-ui:  ## Launch the MLflow UI (http://localhost:5000)
	$(UV) run main.py tune mlflow-ui

# -- Model Evaluation (Phase 7) ------------------------------------------------
evaluate:  ## Evaluate all trained models (RMSE, MAE, MAPE, R2, SHAP, plots)
	$(UV) run main.py evaluate run

evaluate-model:  ## Evaluate a specific model (MODEL=XGBoost)
	$(UV) run main.py evaluate run --model $(MODEL)

evaluate-fast:  ## Quick evaluation without SHAP computation
	$(UV) run main.py evaluate run --no-shap

evaluate-compare:  ## Show evaluation comparison from MySQL
	$(UV) run main.py evaluate compare

evaluate-register:  ## Register an MLflow run (RUN_ID=<id>)
	$(UV) run main.py evaluate register $(RUN_ID)

evaluate-promote:  ## Promote a model version to Production (VERSION=<n>)
	$(UV) run main.py evaluate promote $(VERSION)

# -- Production Predictions (Phase 8) ------------------------------------------
predict:  ## Batch-score all customers using the Production MLflow model
	$(UV) run main.py predict run

predict-month:  ## Score all customers for a specific month (YEAR=2025 MONTH=3)
	$(UV) run main.py predict run --year $(YEAR) --month $(MONTH)

predict-customer:  ## Score a single customer (CUSTOMER_ID=123)
	$(UV) run main.py predict customer $(CUSTOMER_ID)

predict-no-db:  ## Dry-run prediction (no MySQL writes, CSV only)
	$(UV) run main.py predict run --no-db

predict-list:  ## Show recent predictions from MySQL monthly_predictions
	$(UV) run main.py predict list

predict-list-month:  ## Show predictions for a specific month (YEAR=2025 MONTH=3)
	$(UV) run main.py predict list --year $(YEAR) --month $(MONTH)

predict-export:  ## Export predictions to CSV (OUTPUT=reports/predictions/out.csv)
	$(UV) run main.py predict export --output $(OUTPUT)

# -- FastAPI Service (Phase 9) --------------------------------------------------
serve:  ## Start the FastAPI server (development, --reload)
	$(UV) run uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

serve-prod:  ## Start the FastAPI server (production, no reload)
	$(UV) run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 2

serve-port:  ## Start on a custom port (PORT=9000)
	$(UV) run uvicorn src.api.main:app --reload --host 0.0.0.0 --port $(PORT)

api-health:  ## Check API health endpoint
	curl -s http://localhost:8000/health | python3 -m json.tool

api-docs:  ## Open Swagger UI in browser (macOS)
	open http://localhost:8000/docs || xdg-open http://localhost:8000/docs

# -- Business Analytics Dashboard (Phase 10) -----------------------------------
dashboard:  ## Generate all interactive HTML dashboards (business + MLflow)
	$(UV) run main.py dashboard run

dashboard-open:  ## Generate dashboards and open in browser
	$(UV) run main.py dashboard run --open

dashboard-offline:  ## Generate dashboards with embedded Plotly JS (no CDN)
	$(UV) run main.py dashboard run --offline

dashboard-revenue:  ## Generate only the Monthly Revenue dashboard
	$(UV) run main.py dashboard run --section revenue

dashboard-mlflow:  ## Generate only the MLflow dashboard section
	$(UV) run main.py dashboard run --section mlflow

dashboard-list:  ## List previously generated dashboard runs
	$(UV) run main.py dashboard list
