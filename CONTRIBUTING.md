# Contributing to Bakewell Customer Spend Intelligence Platform

Thank you for contributing. This guide covers environment setup, coding standards, testing requirements, and the pull request process.

---

## Table of Contents

1. [Development Setup](#1-development-setup)
2. [Project Layout](#2-project-layout)
3. [Coding Standards](#3-coding-standards)
4. [Testing](#4-testing)
5. [Adding a New ML Model](#5-adding-a-new-ml-model)
6. [Adding a New Feature Transformer](#6-adding-a-new-feature-transformer)
7. [Adding a New API Endpoint](#7-adding-a-new-api-endpoint)
8. [Adding a New Dashboard Section](#8-adding-a-new-dashboard-section)
9. [Pull Request Process](#9-pull-request-process)
10. [Commit Message Format](#10-commit-message-format)

---

## 1. Development Setup

### Prerequisites

- Python 3.11 (see [README §5.1](README.md#51-prerequisites))
- `uv` package manager (see [README §5.1](README.md#51-prerequisites))
- MySQL 8.x running locally with the test database created

### Clone and Install

```bash
git clone <repo-url>
cd bakewell_customer_spend

# Install all dependencies including dev extras
uv sync --all-extras

# Verify the install
uv run python -c "import mlflow, fastapi, plotly; print('OK')"
```

### Test Database

Create a **separate** database for tests — never run integration tests against your development database:

```bash
mysql -u root -p -e "
  CREATE DATABASE IF NOT EXISTS bakewell_spend_test
    CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
  GRANT ALL PRIVILEGES ON bakewell_spend_test.* TO 'bakewell'@'localhost';
  FLUSH PRIVILEGES;
"
mysql -u bakewell -p bakewell_spend_test < database/schema.sql
```

Set the test env var:
```bash
export DB_NAME=bakewell_spend_test
```

### Verify the setup

```bash
make test               # Run unit tests
make lint               # Check code style
make typecheck          # Run mypy
```

---

## 2. Project Layout

```
src/
├── api/             FastAPI service (Phase 9)
├── cli/             Typer CLI commands
├── dashboard/       Plotly dashboards (Phase 10)
├── evaluation/      Model evaluation + SHAP (Phase 7)
├── features/        Feature engineering (Phase 4)
├── mlflow/          MLflow integration layer (Phase 6)
├── prediction/      Prediction pipeline (Phase 8)
├── training/        Model training (Phase 5)
├── tuning/          HPO with Optuna (Phase 6)
└── utils/           Logging, helpers

config/              Hydra YAML configs
database/            schema.sql — DDL only, not executed from Python
tests/
├── unit/            Fast tests, no DB or MLflow
└── integration/     Requires running MySQL + MLflow
```

---

## 3. Coding Standards

### Linting and Formatting

```bash
make lint       # ruff check src/ tests/
make format     # ruff format src/ tests/
make typecheck  # mypy src/ --strict
```

All three must pass before raising a PR. The CI pipeline enforces this.

### Key conventions

**Logging** — use `get_logger(__name__)` from `src/utils/logging.py`. Never use `print()` inside `src/` modules (only in CLI Rich output).

```python
from src.utils.logging import get_logger
logger = get_logger(__name__)

logger.info("Processing {n} customers", n=len(customer_ids))
logger.warning("Feature missing for customer {id}", id=cid)
logger.error("Database write failed: {err}", err=str(e))
```

**Type annotations** — required on all public functions and methods:

```python
def predict_batch(
    self,
    customer_ids: list[int],
    year: int | None = None,
    month: int | None = None,
) -> PredictionResult:
    ...
```

**Dataclasses for internal DTOs** — Pydantic only at the API boundary:

```python
@dataclass
class MyResult:
    records: list[dict]
    count: int
    duration_s: float
```

**Error handling** — always catch specific exceptions; never `except Exception` without re-raising or logging:

```python
try:
    result = store.upsert(prediction)
except sqlalchemy.exc.OperationalError as exc:
    logger.error("DB write failed: {exc}", exc=exc)
    raise RuntimeError("Prediction store unavailable") from exc
```

**No magic constants** — configuration values come from Hydra config, not hardcoded numbers:

```python
# Bad
time.sleep(5)
if rmse < 50.0:

# Good
time.sleep(cfg.evaluation.retry_delay_s)
if rmse < cfg.evaluation.promotion_rmse_threshold:
```

---

## 4. Testing

### Running Tests

```bash
make test                       # Unit tests only (fast)
make test-integration           # Integration tests (requires MySQL + MLflow)
make test-cov                   # Unit tests + HTML coverage report
uv run pytest tests/unit/       # Run a specific folder
uv run pytest -k "test_predict" # Run by name pattern
uv run pytest -x                # Stop on first failure
```

### Coverage Target

Line coverage ≥ 80% on all modules in `src/`. Coverage report is generated at `htmlcov/index.html`. Modules under `src/cli/` are exempt (CLI integration tests are manual).

### Unit Test Requirements

Unit tests must:
- Not connect to MySQL (mock the engine or use in-memory SQLite for query building)
- Not call the MLflow Registry (mock `mlflow.pyfunc.load_model`)
- Run in < 2 seconds per test
- Use `pytest.fixture` for shared setup — no module-level state

```python
# tests/unit/prediction/test_validator.py
import numpy as np
import pytest
from src.prediction.validator import InputValidator

@pytest.fixture
def validator() -> InputValidator:
    return InputValidator(expected_features=["f1", "f2", "f3"])

def test_valid_input_passes(validator: InputValidator) -> None:
    X = np.array([[1.0, 2.0, 3.0]])
    result = validator.validate(X, ["f1", "f2", "f3"])
    assert result.is_valid

def test_nan_raises_error(validator: InputValidator) -> None:
    X = np.array([[1.0, float("nan"), 3.0]])
    result = validator.validate(X, ["f1", "f2", "f3"])
    assert not result.is_valid
    assert any("NaN" in e for e in result.errors)
```

### Integration Test Requirements

Integration tests must:
- Use the `bakewell_spend_test` database (set `DB_NAME` env var)
- Use a local MLflow instance with a temporary SQLite tracking DB
- Clean up rows they insert (use `teardown` or `yield` fixtures)
- Be marked with `@pytest.mark.integration`

```python
# tests/integration/prediction/test_store.py
import pytest
from src.prediction.store import PredictionStore

@pytest.mark.integration
def test_upsert_idempotent(test_engine, sample_prediction_result):
    store = PredictionStore(engine=test_engine)
    store.upsert(sample_prediction_result)
    store.upsert(sample_prediction_result)  # second upsert should not raise
    rows = store.list_predictions(limit=10)
    assert len(rows) == 1                   # not 2 — UPSERT semantics
```

### FastAPI Tests

```python
# tests/unit/api/test_health.py
import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import MagicMock, patch

@pytest.mark.asyncio
async def test_health_returns_ok(mock_app):
    async with AsyncClient(
        transport=ASGITransport(app=mock_app), base_url="http://test"
    ) as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] in ("ok", "degraded")
```

---

## 5. Adding a New ML Model

1. **Add the model spec** in `src/training/models.py`:
   ```python
   ModelSpec(
       name="HistGradientBoosting",
       algorithm_family="ensemble",
       estimator_class=HistGradientBoostingRegressor,
       default_params={"max_iter": 300, "learning_rate": 0.05},
       supports_early_stopping=False,
       mlflow_flavor="sklearn",
   )
   ```

2. **Add a search space** in `src/tuning/search_spaces.py` if you want HPO support:
   ```python
   elif name == "HistGradientBoosting":
       return HistGradientBoostingRegressor(
           max_iter=trial.suggest_int("max_iter", 100, 500),
           learning_rate=trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
           max_depth=trial.suggest_int("max_depth", 3, 10),
       )
   ```

3. **Train and verify**:
   ```bash
   uv run main.py train run --model HistGradientBoosting
   uv run main.py evaluate run --model HistGradientBoosting
   ```

4. **Unit test**: add `tests/unit/training/test_models.py` verifying the spec is well-formed (has a name, estimator class, and MLflow flavor).

---

## 6. Adding a New Feature Transformer

1. **Create the transformer** in `src/features/transformers/my_feature.py`:
   ```python
   from src.features.transformers.base import BaseTransformer

   class MyFeatureTransformer(BaseTransformer):
       name = "my_feature"
       output_columns = ["my_feature_value"]

       def transform(self, df: pd.DataFrame, cutoff_date: date) -> pd.DataFrame:
           # df contains orders up to cutoff_date
           ...
           return result_df  # columns: customer_id, my_feature_value
   ```

2. **Register it** in `src/features/pipeline.py`:
   ```python
   from src.features.transformers.my_feature import MyFeatureTransformer
   ...
   self._transformers.append(MyFeatureTransformer(self.engine))
   ```

3. **Add migration**: add the column to `customer_features` in `database/schema.sql`. Apply via:
   ```bash
   mysql -u bakewell -p bakewell_spend -e "
     ALTER TABLE customer_features ADD COLUMN my_feature_value FLOAT NULL;
   "
   ```

4. **Run the leakage guard**:
   ```bash
   uv run main.py feature-engineering validate
   ```

5. **Re-run feature engineering and training**:
   ```bash
   uv run main.py feature-engineering run
   uv run main.py train run
   uv run main.py evaluate run
   ```

---

## 7. Adding a New API Endpoint

1. **Define the Pydantic schemas** in `src/api/models/requests.py` and `responses.py`.

2. **Add the route** in the appropriate router file (or create a new one under `src/api/routers/`):
   ```python
   @router.get(
       "/my-endpoint",
       response_model=MyResponse,
       summary="Short description",
       description="Longer description for Swagger.",
   )
   async def my_endpoint(
       engine: EngineDep,
       mlflow: MLflowDep,
   ) -> MyResponse:
       ...
   ```

3. **Register the router** in `src/api/main.py` if it's a new router file:
   ```python
   from src.api.routers import my_router
   _app.include_router(my_router.router)
   ```

4. **Test**:
   ```bash
   uv run uvicorn src.api.main:app --reload
   curl http://localhost:8000/my-endpoint
   # Check: http://localhost:8000/docs
   ```

5. **Unit test** the router with `httpx.AsyncClient`.

---

## 8. Adding a New Dashboard Section

1. **Add the data fetcher** in `src/dashboard/data/business.py` (or `mlflow_data.py`):
   ```python
   def get_my_data(engine: Engine) -> pd.DataFrame:
       return _safe_query(
           engine,
           "SELECT ... FROM ...",
       )
   ```

2. **Add the chart module** in `src/dashboard/charts/my_section.py`:
   ```python
   _PALETTE = ["#636EFA", "#EF553B", "#00CC96"]

   def _empty(title: str) -> go.Figure:
       fig = go.Figure()
       fig.update_layout(template="plotly_dark", title=title)
       return fig

   def my_chart(df: pd.DataFrame) -> go.Figure:
       if df.empty:
           return _empty("My Chart")
       ...
   ```

3. **Wire it into the orchestrator** in `src/dashboard/orchestrator.py`:
   ```python
   def _build_my_section(self, data: dict[str, pd.DataFrame]) -> list[go.Figure]:
       df = data.get("my_data", pd.DataFrame())
       return [
           self._safe_fig(my_charts.my_chart, df),
       ]
   ```
   Then call `builder.add_section("My Section", figs)` in `run()`.

4. **Add config toggle** in `config/dashboard.yaml`:
   ```yaml
   sections:
     my_section: true
   ```

5. **Test**:
   ```bash
   uv run main.py dashboard run --section my_section --open
   ```

---

## 9. Pull Request Process

1. **Branch** off `main`:
   ```bash
   git checkout -b feat/my-feature
   ```

2. **Make your changes** following the coding standards above.

3. **Run the full check suite**:
   ```bash
   make lint
   make format
   make typecheck
   make test
   ```

4. **Verify no encoding issues** in any new Python files:
   ```bash
   for f in $(git diff --name-only HEAD | grep '\.py$'); do
     python3 -c "import ast, pathlib; ast.parse(pathlib.Path('$f').read_bytes().decode('utf-8'))" \
       && echo "OK: $f" || echo "FAIL: $f"
   done
   ```

5. **Open the PR** with:
   - A clear title: `feat: add HistGradientBoosting model` / `fix: MAPE zero-division` / `docs: update CLI reference`
   - A description covering: what changed, why, how to test it
   - Screenshots of new dashboards or API responses if relevant

6. **Checklist before merge**:
   - [ ] `make lint` passes
   - [ ] `make typecheck` passes
   - [ ] `make test` passes with coverage ≥ 80%
   - [ ] No hardcoded connection strings or passwords
   - [ ] No `joblib.load()` calls
   - [ ] No DDL in Python files
   - [ ] New config keys documented in `README.md §12`
   - [ ] New CLI commands documented in `README.md §11`

---

## 10. Commit Message Format

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <subject>

[optional body]

[optional footer]
```

**Types**: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `perf`

**Scopes**: `api`, `cli`, `dashboard`, `evaluation`, `features`, `mlflow`, `prediction`, `training`, `tuning`, `config`, `db`

**Examples**:
```
feat(prediction): add single-customer CLI command

fix(dashboard): handle empty DataFrame in category_trend()

refactor(api): extract pagination logic to shared util

docs(readme): add troubleshooting section for MLflow

test(prediction): add integration test for UPSERT idempotency

chore(deps): bump mlflow to 2.14.0
```

Subject line rules:
- 72 characters max
- Imperative mood ("add", "fix", "update" — not "added", "fixed")
- No full stop at the end
