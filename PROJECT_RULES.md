# Project Rules — Bakewell Customer Spend Intelligence Platform

These rules apply to all code, configuration, and documentation in this repository. They represent hard constraints discovered during the 11-phase build.

---

## 1. Python and Runtime

| Rule | Reason |
|---|---|
| **Python 3.11 only** | `pyproject.toml` requires `python = "~3.11"`. The feature set (tomllib, `typing.Self`, `match` statements) is pinned to 3.11. |
| **`uv` only — no pip, no conda** | All installs go through `uv sync` or `uv add`. Never run `pip install`, `conda install`, or create a `conda.yaml`. |
| **`hatchling` build backend** | `pyproject.toml` uses `[build-system] requires = ["hatchling"]`. Do not replace with setuptools or flit. |
| **No `__future__ annotations`** | Pydantic v2 validators use `Annotated[...]` directly; future annotations can break field resolution at runtime. |

---

## 2. Database

| Rule | Reason |
|---|---|
| **DML only — no DDL from Python** | All tables, indexes, and constraints are defined in `database/schema.sql`. The application must never execute `CREATE`, `ALTER`, `DROP`, or `TRUNCATE` — only `SELECT`, `INSERT`, `UPDATE`, `DELETE`. |
| **MySQL 8.x — no SQLite in production** | The schema uses MySQL-specific syntax (`ON DUPLICATE KEY UPDATE`, `DATE_FORMAT`, charset declarations). SQLAlchemy is configured with `mysql+pymysql://`. |
| **SQLAlchemy 2.x `text()` for raw SQL** | All raw SQL must be wrapped in `sqlalchemy.text()`. Never pass a bare string to `engine.execute()` (removed in SA 2.0). |
| **UPSERT via `ON DUPLICATE KEY UPDATE`** | `customer_features` and `monthly_predictions` both use this pattern. Do not delete + re-insert — concurrent reads during deletion window will miss rows. |
| **Connection pooling — do not bypass** | Use the engine returned by `create_engine_from_config()`. Never create throwaway engines per request. |
| **`feature_date` is the snapshot key** | Always `ORDER BY feature_date DESC LIMIT 1` when fetching the latest features per customer. Never assume the last-inserted row is the latest. |

---

## 3. MLflow

| Rule | Reason |
|---|---|
| **Load Production models via the Registry only** | Always `mlflow.pyfunc.load_model("models:/bakewell-spend-predictor/Production")`. Never `joblib.load()`, `pickle.load()`, or any direct file path to a model artifact. |
| **Three experiments — use the correct one** | Training/HPO → `bakewell-spend-intelligence`. Evaluation → `bakewell-model-evaluation`. Inference → `bakewell-inference`. Do not log to the wrong experiment. |
| **Nested runs for HPO** | Optuna studies use one parent run per study, one child run per trial. Always call `mlflow.start_run(nested=True)` inside the objective function. |
| **Tag `training_run_id` on Registry versions** | When registering a new model version, set the MLflow tag `training_run_id` to the `training_metrics.run_id` value. The `PredictionStore` depends on this tag to resolve the FK. |
| **`bakewell-inference` runs are read-only after creation** | The `InferenceLogger` creates one run per prediction batch. Never update a completed inference run. |
| **SQLite backend is local only** | `sqlite:///mlruns/mlflow.db` works for development and testing. For production, migrate to MySQL or the hosted MLflow tier. |

---

## 4. FastAPI Service

| Rule | Reason |
|---|---|
| **Model loaded once at startup** | `app.state.loaded_model` is populated in the lifespan context. `get_pipeline()` pre-injects it. Never call the Model Registry inside a request handler. |
| **Degraded mode is valid** | If model loading fails at startup, `app.state.loaded_model = None`. The API still starts. `/health` returns `"degraded"`. `/predict` returns `503`. Do not raise on startup failure. |
| **Pydantic v2 — use `ConfigDict`** | Never use the Pydantic v1 `class Config:` inner class. Use `model_config = ConfigDict(...)`. Use `model_dump(mode="json")` not `.dict()`. |
| **Raise `HTTPException` — never return raw errors** | Exception handlers in `src/api/main.py` convert `ValueError`, `RuntimeError`, and `ValidationError` to structured JSON. Let them — don't format error strings manually in routers. |
| **`X-Request-ID` must pass through** | The middleware reads `X-Request-ID` from the request header (caller-supplied) and falls back to `uuid4()`. Always echo it back in the response header. |
| **Max batch size: 10 000** | `BatchPredictRequest.customer_ids` has `max_length=10_000`. Enforce this at the Pydantic level — do not add a secondary check in the router. |

---

## 5. Configuration (Hydra)

| Rule | Reason |
|---|---|
| **All config via Hydra + OmegaConf** | Never hardcode connection strings, paths, or model names. All values live in `config/*.yaml` and are accessible via `compose(config_name="config")`. |
| **Secrets via `${oc.env:VAR,default}` only** | Passwords and keys must not appear in YAML files. Use OmegaConf's `oc.env` resolver and a `.env` file. |
| **Do not import config files directly** | Always load config through Hydra's `compose()` API. Never `with open("config/database.yaml") as f: yaml.safe_load(f)`. |
| **CLI overrides have the highest precedence** | `uv run main.py train run database.pool_size=20` overrides the YAML value. This is intentional — don't suppress it. |

---

## 6. Machine Learning

| Rule | Reason |
|---|---|
| **No data leakage** | Feature engineering must use only data available strictly before the target period cutoff. `LeakageGuard` in `src/features/` enforces this — run it before every training run. |
| **MAPE is zero-safe** | Always apply `nonzero_mask = y_true != 0` before computing MAPE. Zero actual values produce undefined percentage error. |
| **Cross-validation before full-fit** | Always run CV first, report CV metrics to MLflow, then re-train on the full training set. Never skip CV to save time. |
| **`customer_features` is the canonical feature source** | The prediction pipeline reads from `customer_features`, not from `orders` or `customers` directly. Ensure feature engineering has been run before prediction. |
| **Column alignment at inference** | `FeaturePreprocessor._align()` reindexes incoming columns to match the training column order. Never assume inference data columns arrive in the same order as training. |
| **SHAP with fallback** | Use `TreeExplainer` for tree models, `LinearExplainer` for linear models, `KernelExplainer` as fallback. Never hard-code a single SHAP explainer type. |

---

## 7. Prediction Pipeline

| Rule | Reason |
|---|---|
| **One MLflow inference run per batch** | Each call to `predict_batch()` creates exactly one run in `bakewell-inference`. Do not create a run per customer. |
| **`PredictionPipeline._loaded_model` is a cache** | After the first call to `load_model()`, subsequent calls skip the Registry. This is intentional — do not reset the cache between predictions in the same process. |
| **`prediction_year/month` defaults to next month** | `_resolve_prediction_period()` computes `date.today() + timedelta(days=32)` and extracts year/month. This is the canonical default — do not change the offset without updating tests. |
| **UPSERT, not delete-insert** | `monthly_predictions` uses `ON DUPLICATE KEY UPDATE` on `(customer_id, run_id, prediction_year, prediction_month)`. Re-running predictions for the same period silently updates. |
| **Sentinel `run_id` as last resort** | If `_resolve_run_id()` cannot find a `training_metrics` row, it uses `"INFERENCE_v{version}"`. This keeps `NOT NULL` constraints satisfied without failing the batch. |

---

## 8. Dashboards

| Rule | Reason |
|---|---|
| **Empty DataFrame resilience** | Every chart function must handle `if df.empty` and return `_empty(title)` — a blank `plotly_dark` figure. Never raise if data is missing. |
| **CDN Plotly.js by default** | `include_plotlyjs="cdn"` in `DashboardBuilder.build()`. Use `--offline` only when network access is not available (it inflates file size by ~3 MB). |
| **No blocking DB calls in chart functions** | Data fetching happens in `DashboardOrchestrator._fetch_all_data()`. Chart functions only accept pre-fetched DataFrames. |
| **Double-`%%` in SQL format strings** | MySQL `DATE_FORMAT(col, '%%Y-%%m')` — the `%%` escapes the `%` inside Python string formatting. A single `%Y` will be consumed by Python's `%`-style formatting. |

---

## 9. Code Style

| Rule | Reason |
|---|---|
| **Ruff for linting and formatting** | `make lint` runs `ruff check`. `make format` runs `ruff format`. Line length: 100. Do not configure Black or isort separately. |
| **Loguru for logging — no `print()`** | All runtime output goes through `get_logger(__name__)` from `src/utils/logging.py`. `print()` is allowed only in CLI output rendered by Rich / Typer. |
| **Dataclasses for internal data transfer** | Internal pipeline objects (`PredictionResult`, `PreprocessedFeatures`, `EvaluationResult`) use `@dataclass`. Pydantic is reserved for API request/response validation. |
| **Type annotations on all public methods** | Every function in `src/` must have parameter and return type annotations. `mypy --strict` should pass on all modules under `src/`. |
| **No wildcard imports** | Never `from module import *`. All symbols must be explicitly imported. |

---

## 10. File Writing (Development)

| Rule | Reason |
|---|---|
| **Use bash heredoc for Python files** | On Windows, the Edit/Write tools can introduce UTF-8 box-drawing characters (`\xe2\x94\x80`) when writing long files with separator comments. Always write Python files with `cat > file << 'PYEOF'` in bash. |
| **Verify with `ast.parse()` after write** | After writing a large Python file, run `python3 -c "import ast, pathlib; ast.parse(pathlib.Path('file.py').read_bytes().decode('utf-8'))"` to catch encoding errors. |
| **No Windows-style line endings (CRLF)** | All `.py`, `.yaml`, `.md`, and `.sql` files must use Unix line endings (LF). Configure your editor accordingly. |

---

## 11. Testing

| Rule | Reason |
|---|---|
| **Unit tests in `tests/unit/`, integration in `tests/integration/`** | Integration tests hit the real MySQL database — they require a running DB and will mutate data in the test schema. Never run integration tests against production. |
| **Use a separate test database** | The integration test suite expects `DB_NAME=bakewell_spend_test`. Never point tests at the same database as development or production. |
| **Mock MLflow in unit tests** | Unit tests for the training, evaluation, and prediction modules must mock `mlflow.start_run()` and `mlflow.pyfunc.load_model()`. Integration tests may use a real local MLflow instance with a separate SQLite DB. |
| **`pytest-asyncio` for FastAPI tests** | All tests for `src/api/` must use `@pytest.mark.asyncio` and the `httpx.AsyncClient` with the `ASGITransport`. |
