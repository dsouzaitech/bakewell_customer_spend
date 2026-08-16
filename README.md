# Bakewell Customer Spend Intelligence Platform

![Python](https://img.shields.io/badge/python-3.11-blue)
![uv](https://img.shields.io/badge/package%20manager-uv-de5fe9)
![MySQL](https://img.shields.io/badge/database-MySQL%208.x-4479A1)
![MLflow](https://img.shields.io/badge/experiment%20tracking-MLflow-0194E2)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![scikit--learn](https://img.shields.io/badge/ML-scikit--learn-F7931E)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-006400)
![License: MIT](https://img.shields.io/badge/license-MIT-informational)

An end-to-end, MLOps-style platform that predicts a customer's spend for the
next calendar month from transaction history, tracks every training run with
MLflow, and serves predictions through a FastAPI service and a set of
interactive Plotly dashboards.

## Project Overview

Bakewell simulates a mid-size retailer's customer analytics stack: raw
transactions land in MySQL, a feature-engineering pipeline turns them into
RFM and behavioural features, ten regression algorithms are trained and
compared with 5-fold cross-validation, Optuna tunes the strongest candidates,
and the winning model is registered in the MLflow Model Registry and promoted
to `Production`. From there, a FastAPI service loads the registered model
once at startup and serves single and batch spend predictions, while a set
of Plotly-based HTML dashboards summarise revenue, customer, and model-health
metrics for a non-technical audience.

The platform is designed to run entirely against **synthetic / local**
MySQL data rather than a production data source, so it can be cloned and run
end-to-end without any external service or paid API. It ships with the
MySQL schema and no proprietary data — see the data note in
[Running the ML Pipeline](#running-the-ml-pipeline) for how to populate it.

The pipeline covers: customer-level spend prediction, feature engineering
with leakage protection, ten-model comparison, Optuna hyperparameter
optimisation, full MLflow experiment tracking and model registry, a FastAPI
inference layer, and interactive Plotly analytics.

## Business Use Cases

Predicting next-month customer spend from historical transaction behaviour
supports several downstream retail workflows: prioritising high-value
customers for retention campaigns, forecasting near-term revenue at the
customer or cohort level, ranking leads for marketing spend, segmenting the
customer base by predicted value for differentiated treatment, flagging
at-risk customers before they churn, and feeding demand signals into
inventory and sales-prioritisation decisions.

## Key Features

- RFM (recency, frequency, monetary) and behavioural feature engineering,
  including lag, rolling-window, growth-rate, and lifetime-value transformers.
- A `LeakageGuard` in the feature pipeline to catch look-ahead / target leakage.
- Ten regression algorithms trained and cross-validated in one run (Linear,
  Ridge, Lasso, ElasticNet, Random Forest, Extra Trees, Gradient Boosting,
  XGBoost, LightGBM, CatBoost).
- Optuna hyperparameter optimisation (TPE sampler, median pruner) for the
  tunable tree-based models, logged as nested MLflow runs.
- Full MLflow experiment tracking across three separate experiments
  (training, evaluation, inference) and a Model Registry with staged
  promotion to `Production`.
- Automated evaluation: RMSE / MAE / MAPE / R², SHAP explainability, and
  HTML evaluation reports.
- Batch and single-customer prediction pipeline that loads the `Production`
  model once and persists results to MySQL.
- A FastAPI REST service with health checks, model-info endpoints, and
  prediction endpoints, with graceful "degraded mode" if no model is
  registered yet.
- Interactive Plotly business and MLflow dashboards, exportable as
  self-contained HTML.
- Hydra/OmegaConf-based configuration (composable YAML, CLI overrides,
  environment-variable interpolation).
- A Typer-based CLI (`bakewell` / `uv run main.py`) covering every stage of
  the pipeline.
- MySQL 8.x persistence via SQLAlchemy 2.x, with Alembic migrations for
  schema evolution.

## Architecture

```mermaid
flowchart TD
    A[Transaction Data<br/>user-provided] --> B[(MySQL 8.x)]
    B --> C[Feature Engineering<br/>RFM + behavioural features]
    C --> D[Model Training<br/>10 regression algorithms, 5-fold CV]
    D --> E[Optuna HPO]
    E --> F[MLflow Tracking<br/>3 experiments]
    F --> G[Model Evaluation<br/>RMSE / MAE / MAPE / R2 / SHAP]
    G --> H[MLflow Model Registry<br/>Production stage]
    H --> I[Prediction Pipeline]
    I --> J[FastAPI Service]
    I --> K[Plotly Dashboards]
    B -.->|customer_features, monthly_predictions| I
```

## Technology Stack

| Category            | Technology                                |
| -------------------- | ------------------------------------------ |
| Language              | Python 3.11                                |
| Package Manager       | uv                                         |
| Database              | MySQL 8.x (SQLAlchemy 2.x + Alembic)       |
| ML                    | scikit-learn, XGBoost, LightGBM, CatBoost  |
| HPO                   | Optuna                                     |
| Experiment Tracking    | MLflow (local SQLite backend by default)   |
| Explainability         | SHAP                                       |
| API                    | FastAPI + Uvicorn                          |
| Configuration          | Hydra / OmegaConf                          |
| CLI                    | Typer + Rich                               |
| Visualisation           | Plotly (dashboards), Matplotlib/Seaborn (EDA/evaluation plots) |
| Testing                | pytest, pytest-cov                         |
| Lint / Types           | Ruff, mypy                                 |

## Project Structure

```text
bakewell_customer_spend/
├── alembic/                # Alembic migration environment
├── config/                 # Hydra configuration (one sub-directory per group)
│   ├── api/api.yaml
│   ├── app/app.yaml
│   ├── config.yaml         # root config — composes all groups below
│   ├── dashboard/dashboard.yaml
│   ├── database/database.yaml
│   ├── evaluation/evaluation.yaml
│   ├── logging/logging.yaml
│   ├── mlflow/mlflow.yaml
│   ├── prediction/prediction.yaml
│   └── tuning/tuning.yaml
├── data/                   # raw / processed / synthetic data (git-ignored)
├── database/                # SQLAlchemy ORM layer + raw SQL schema
│   ├── schema.sql           # MySQL DDL — source of truth for the schema
│   ├── seed.sql
│   ├── models.py / base.py / database.py / session.py
├── models/                  # local model artefacts (git-ignored)
├── reports/                  # generated figures, metrics, dashboards (git-ignored)
├── src/
│   ├── api/                  # FastAPI app, routers, request/response models
│   ├── cli/                  # Typer CLI (bakewell / main.py)
│   ├── dashboard/             # Plotly dashboard builder + chart modules
│   ├── data/                  # data loading + validation
│   ├── database/               # SQLAlchemy engine factory + repository helpers
│   ├── eda/                    # 9 exploratory-analysis modules
│   ├── evaluation/              # model evaluation, SHAP, reporting
│   ├── features/                 # feature engineering pipeline + transformers
│   ├── mlflow/                    # MLflow config / manager / registry helpers
│   ├── prediction/                 # production prediction pipeline
│   ├── training/                    # cross-validated model training
│   ├── tuning/                       # Optuna hyperparameter optimisation
│   ├── utils/                         # config, logging, I/O helpers
│   └── visualization/                  # Matplotlib/Seaborn plot helpers (EDA)
├── tests/                    # pytest suite (unit + degraded-mode API tests)
├── main.py                   # CLI entry-point (thin proxy to src.cli.main)
├── pyproject.toml
└── uv.lock
```

## Prerequisites

- Python 3.11
- [uv](https://github.com/astral-sh/uv)
- MySQL 8.x
- Git

## Installation

```bash
git clone <repository-url>
cd bakewell_customer_spend
uv sync
```

`uv sync` creates a local `.venv` and installs every dependency pinned in
`uv.lock`, so the environment is reproducible across machines. Use
`uv sync --all-extras` to also install the `dev` extras (pytest, ruff, mypy,
pre-commit, notebook tooling).

## Environment Configuration

Copy the example environment file and fill in your local values:

```bash
# Linux / macOS
cp .env.example .env
```

```powershell
# Windows (PowerShell)
copy .env.example .env
```

`.env` holds local secrets (database password, app secret key) and must
**never** be committed — it is already excluded via `.gitignore`. At minimum,
set `DB_USER` and `DB_PASSWORD` to match the MySQL user you create below.
Every other variable has a sane local-development default (see
`.env.example` for the full, grouped list: Application, Database, API,
MLflow, Paths, Optuna, Logging).

## Database Setup

1. **Install MySQL 8.x** and make sure the server is running locally.

2. **Create an application user** (optional but recommended — the schema
   script itself creates the database):

   ```sql
   mysql -u root -p
   ```

   ```sql
   CREATE USER IF NOT EXISTS 'bakewell_user'@'localhost'
       IDENTIFIED BY 'replace-with-your-password';
   GRANT ALL PRIVILEGES ON bakewell_spend.* TO 'bakewell_user'@'localhost';
   FLUSH PRIVILEGES;
   ```

3. **Apply the schema** — `database/schema.sql` creates the `bakewell_spend`
   database and all tables (`customers`, `products`, `transactions`,
   `monthly_spend`, `customer_features`, `training_metrics`,
   `evaluation_results`, `monthly_predictions`) in one shot:

   ```bash
   mysql -u root -p < database/schema.sql
   ```

4. **Verify:**

   ```bash
   mysql -u root -p bakewell_spend -e "SHOW TABLES;"
   ```

Subsequent schema changes go through Alembic (`make db-migrate MSG="..."`,
`make db-upgrade`) rather than editing `schema.sql` directly — see
`database/README.md` for the full ORM-vs-SQL rationale.

## Running the ML Pipeline

> **Data note:** `database/seed.sql` is an intentional no-op — it defers to
> "the Python data generation pipeline", but no such generator command is
> currently implemented in `src/cli/commands/data.py` (only `data list-files`
> exists there). To run the pipeline below, load `customers` / `products` /
> `transactions` into MySQL yourself first (your own CSV import, fixtures,
> or a generator script you add under `src/data/`) — everything downstream
> of that (EDA, feature engineering, training, tuning, evaluation,
> prediction, the API, and the dashboards) is implemented and runnable
> against whatever data is in those tables.

Once `transactions` has data, run the stages in order (each depends on the
previous stage's MySQL data):

```bash
uv run main.py eda run                  # 9 EDA report modules
uv run main.py feature-engineering run  # RFM + behavioural features -> customer_features
uv run main.py train run                # 10 models, 5-fold CV
uv run main.py tune run                 # Optuna HPO for the tunable models
uv run main.py evaluate run             # metrics, SHAP, registers a Production model
uv run main.py predict run              # batch-score all customers
uv run main.py dashboard run            # generate the Plotly HTML dashboards
```

Each command has additional options — run `uv run main.py <command> --help`
for the full list, or see the `Makefile` for common shortcuts (`make train`,
`make tune`, `make evaluate`, `make predict`, `make dashboard`, etc.).

Useful variants:

```bash
uv run main.py train run --model XGBoost --model LightGBM
uv run main.py train run --dry-run          # skip MySQL writes + artefacts
uv run main.py tune run --trials 10         # quick HPO smoke test
uv run main.py evaluate run --no-shap       # skip SHAP for a faster run
uv run main.py predict customer 123         # score a single customer
uv run main.py dashboard run --offline      # embed Plotly JS (no CDN)
```

## MLflow

MLflow runs locally with **no external services required**: the tracking
backend and artifact store both default to files under the project root
(`config/mlflow/mlflow.yaml`):

```text
backend_store_uri: sqlite:///mlruns/mlflow.db
tracking_uri:      sqlite:///mlruns/mlflow.db
artifact_location: mlartifacts
```

Start the MLflow UI:

```bash
uv run main.py tune mlflow-ui
```

Then open <http://localhost:5000>.

Three separate experiments keep runs organised:

| Experiment | Used by |
|---|---|
| `bakewell-spend-intelligence` | Training + HPO (nested Optuna runs) |
| `bakewell-model-evaluation` | `evaluate run` |
| `bakewell-inference` | Every `predict` batch |

`MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, and
`MLFLOW_BACKEND_STORE_URI` environment variables override the YAML config if
you point the project at a remote MLflow server instead.

Models are registered under `bakewell-spend-predictor` in the MLflow Model
Registry; `evaluate run` promotes the best-performing model to the
`Production` stage automatically (`auto_promote_best: true` in
`config/evaluation/evaluation.yaml`). The prediction pipeline and the
FastAPI service always load `models:/bakewell-spend-predictor/Production` —
never a local file path.

## FastAPI

Start the development server:

```bash
uv run uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

or via the CLI shortcut:

```bash
make api      # development, --reload
make serve    # production, no reload, 2 workers
```

Verified endpoints (from `src/api/routers/`):

```text
GET  /                 root / welcome
GET  /health            liveness + component health (MySQL, MLflow, model)
GET  /model/info         full Production model metadata
GET  /model/version       brief version/stage/algorithm
GET  /model/experiments    MLflow experiments with run counts
GET  /customers            paginated customer feature snapshot
POST /predict                single-customer prediction
POST /batch_predict            batch prediction (up to 10,000 customers)
```

Swagger UI: <http://localhost:8000/docs> · ReDoc: <http://localhost:8000/redoc>

If no `Production` model is registered yet, the API still starts — it runs
in **degraded mode**: `/health` reports `"degraded"` and `/predict` /
`/batch_predict` return `503` until `uv run main.py evaluate run` registers
one.

## Dashboard

```bash
uv run main.py dashboard run              # all sections
uv run main.py dashboard run --section revenue
uv run main.py dashboard run --offline    # embed Plotly JS (no CDN needed)
uv run main.py dashboard open             # open the latest run in a browser
```

HTML dashboards are written to `reports/dashboards/<timestamp>/`. By default
charts load Plotly.js from a CDN (`config/dashboard/dashboard.yaml:
include_plotlyjs: "cdn"`), which keeps file sizes small but needs internet
access to view; pass `--offline` to embed Plotly.js directly in the HTML for
fully offline viewing. Sections: revenue, customer, regional, categories,
forecast, features, mlflow.

## Model Development

Ten regression algorithms are trained under identical 5-fold cross-validation
in every `train run`: Linear Regression, Ridge, Lasso, ElasticNet, Random
Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, and CatBoost.
Random Forest, XGBoost, LightGBM, and CatBoost are additionally tunable via
Optuna (`tune run`), using a TPE sampler with a median pruner and nested
MLflow runs (one parent run per study, one child run per trial).

`evaluate run` scores every trained model on RMSE, MAE, MAPE, and R², adds
SHAP-based feature-importance explanations, writes an HTML evaluation report
per model, and (by default) promotes the best model on the test-split RMSE
ranking to the MLflow Registry's `Production` stage. This repository ships
with synthetic data and no pre-trained artefacts, so it does not publish
specific accuracy numbers — running the pipeline end-to-end reproduces them
locally.

## Configuration

Configuration is composed by Hydra from `config/config.yaml`, which merges
one YAML file per group (`database`, `logging`, `app`, `mlflow`, `tuning`,
`evaluation`, `prediction`, `api`, `dashboard`). Most values resolve from
environment variables via `${oc.env:VAR_NAME,default}` interpolation, so
`.env` is the primary way to configure a local run.

The CLI is Typer-based, not a `@hydra.main` entry-point, so config values are
**not** overridable with Hydra's `key=value` dot-syntax on the command line —
each command instead exposes its own explicit flags (verified via
`uv run main.py <command> <subcommand> --help`), for example:

```bash
uv run main.py train run --folds 10 --horizon 90 --seed 0
uv run main.py evaluate run --report-dir reports/evaluation --tracking-uri sqlite:///mlruns/mlflow.db
uv run main.py tune run --trials 100 --folds 5 --timeout 3600
```

## Testing

```bash
uv run pytest
```

The suite covers data validation and feature-engineering unit tests, the
SQLAlchemy repository layer (against an in-memory SQLite database), and the
FastAPI HTTP layer in degraded mode (no live MySQL / registered model
required). Coverage reporting is enabled by default
(`pyproject.toml: [tool.coverage.report]`); the current unit-test suite
covers the data/API/repository layers only — the MySQL- and MLflow-heavy
training, tuning, and dashboard pipelines are exercised via the CLI instead
of under coverage.

Lint and type-check:

```bash
uv run ruff check src tests
uv run mypy src
```

## Troubleshooting

**`Can't connect to MySQL server` / health check reports `"degraded"`**
Confirm MySQL is running and `DB_HOST` / `DB_PORT` / `DB_USER` /
`DB_PASSWORD` in `.env` match a working local connection
(`mysql -u <user> -p -h <host> -P <port>`).

**Missing `.env`**
Commands read configuration via Hydra's `${oc.env:...}` interpolation and
`python-dotenv`; without a `.env` file most values fall back to local
development defaults, but `DB_PASSWORD` will be empty — copy
`.env.example` first.

**`/predict` or `/model/info` returns `503`**
No model is registered in the MLflow Registry's `Production` stage yet. Run
`uv run main.py evaluate run` (after `train run`) to train, evaluate, and
auto-promote a model, then restart the API.

**MLflow UI won't start / "address already in use"**
Another process is already bound to port 5000 — stop it or run
`uv run mlflow ui --port <other-port> --backend-store-uri sqlite:///mlruns/mlflow.db`.

**API port conflict**
Pass a different port: `uv run uvicorn src.api.main:app --port 8001`, or
`make serve-port PORT=9000`.

**Missing database tables**
Re-run `mysql -u root -p < database/schema.sql` — it uses
`CREATE TABLE IF NOT EXISTS`, so it is safe to re-apply.

## Security

Never commit:

```text
.env
credentials or passwords
API keys or tokens
private certificates
local database files (*.db, *.sqlite, *.sqlite3)
generated MLflow artifacts (mlruns/, mlartifacts/)
```

`.env.example` in this repository contains placeholder values only — real
credentials belong in a local, git-ignored `.env`.

## Future Enhancements

The following are **not implemented** and are listed only as possible next
steps:

- Containerisation (Docker / docker-compose for MySQL + API + MLflow).
- CI/CD (automated lint, type-check, and test workflow).
- Cloud deployment (e.g. Azure ML / a managed MLflow tracking server).
- Model monitoring and data-drift detection in production.
- Kubernetes deployment manifests.

## License

Distributed under the MIT License — see [`LICENSE`](LICENSE).
