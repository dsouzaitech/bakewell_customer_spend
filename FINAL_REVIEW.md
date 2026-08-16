# Final Project Review — Bakewell Customer Spend Intelligence Platform

> Scope: cross-phase consistency audit, dead code identification, and refactoring recommendations across all 11 phases.

---

## 1. Executive Summary

The 11-phase build is functionally complete. All target capabilities — data generation, EDA, feature engineering, model training, HPO, evaluation, prediction pipeline, REST API, and interactive dashboards — are implemented and verified. This review identifies **4 structural issues** and **7 refactoring recommendations** that should be addressed before treating the codebase as production-grade.

---

## 2. Cross-Phase Consistency Findings

### 2.1 Orphaned Phase 1 Scaffold Directories

**Severity: HIGH — dead code that will confuse contributors**

Four directories were created during Phase 1 scaffolding and were superseded by later phases. They are never imported by the active application stack (`src/api/main.py`, `src/cli/main.py`, or any Phase 8–10 module). They exist purely as dead code:

| Orphaned directory | Superseded by | Evidence |
|---|---|---|
| `src/api/routes/` | `src/api/routers/` (Phase 9) | `main.py` includes only `routers/`; `routes/` is never imported |
| `src/api/schemas/` | `src/api/models/` (Phase 9) | Only `routes/` imports from `schemas/`; that import is itself dead |
| `src/models/` | MLflow pyfunc pattern (Phase 5/8) | `BaseModel.save/load` wraps joblib — contradicts the no-joblib rule |
| `src/pipelines/` | Phase-specific pipeline classes | `BasePipeline` has no subclasses; not imported anywhere |
| `src/data/` | Per-module data loaders | `DataLoader` referenced only within `src/data/` itself |
| `src/database/` | SQLAlchemy `text()` pattern | `BaseRepository` not used by any Phase 3–10 code |

**Recommended action:** Delete all six directories. Verify with grep before deletion:
```bash
grep -r "from src.api.routes\|from src.api.schemas\|from src.models\|from src.pipelines\|from src.data\|from src.database" src/ --include="*.py" | grep -v "src/api/routes\|src/api/schemas\|src/models/\|src/pipelines/\|src/data/\|src/database/"
# Should return zero lines — confirming no active code imports from these modules
rm -rf src/api/routes src/api/schemas src/models src/pipelines src/data src/database
```

---

### 2.2 Joblib Present in the Codebase

**Severity: HIGH — violates the core no-joblib rule**

Two files contain active `joblib` calls that survived from early phases:

**`src/utils/io.py`** — `save_model()` / `load_model()` are thin wrappers around `joblib.dump` / `joblib.load`.

**`src/training/persistence.py`** — `serialize_model()` / `deserialize_model()` use joblib to checkpoint fitted estimators to disk during the cross-validation phase (Phase 5).

**`src/models/base.py`** — `BaseModel.save()` and `BaseModel.load()` call `src.utils.io.save_model` / `load_model`, which are the joblib wrappers above.

The _prediction pipeline_ (`src/prediction/loader.py`) correctly uses `mlflow.pyfunc.load_model()` exclusively. The issue is that `src/training/persistence.py` still writes `.joblib` files as a CV checkpoint mechanism, and `src/models/base.py` exposes a public `.load()` that reads them. Any developer following `BaseModel.load()` will load from joblib, not from the Registry.

**Recommended action:**

- **`src/training/persistence.py`**: Replace joblib checkpoints with in-memory model passing. CV folds run sequentially within a single Python process — there is no need to serialize to disk between folds. Remove the `.joblib` file path logic entirely.
- **`src/utils/io.py`**: Delete `save_model()` and `load_model()`. Keep the file for other I/O utilities (CSV helpers, path resolution). Remove the `import joblib` line.
- **`src/models/base.py`**: Remove `save()` and `load()` from `BaseModel` — or redirect `load()` to use MLflow: `return mlflow.pyfunc.load_model(f"models:/{name}/Production")`.

---

### 2.3 Evaluator Name Collision Between Phase 5 and Phase 7

**Severity: MEDIUM — causes import confusion**

Two evaluators have similar names and overlapping responsibilities:

- **`src/training/evaluator.py`** — lightweight CV evaluator. Contains `evaluate()` function, `EvaluationResult` and `CVMetrics` dataclasses. Called by `src/training/trainer.py` during cross-validation.
- **`src/evaluation/evaluator.py`** — full Phase 7 evaluation orchestrator (`EvaluationOrchestrator`). Contains `ModelEvaluationResult`. Called by `src/cli/commands/evaluate.py`.

These serve genuinely different purposes. But `EvaluationResult` exists in both, and a developer grepping for "EvaluationResult" will find two definitions.

**Recommended action:**

- Rename `src/training/evaluator.py` → `src/training/cv_metrics.py`
- Rename its classes: `EvaluationResult` → `FoldMetrics`, `CVMetrics` → `CrossValidationSummary`
- Update the one import in `src/training/trainer.py`: `from src.training.cv_metrics import FoldMetrics, CrossValidationSummary`
- This eliminates the namespace collision with no behaviour change.

---

### 2.4 `src/visualization/` Unused

**Severity: LOW**

`src/visualization/plots.py` and `src/visualization/utils.py` are Phase 1 stubs for Matplotlib/Seaborn plots. All production visualisation is done by Plotly in `src/dashboard/charts/` and `src/evaluation/plots.py`. The `src/visualization/` directory is never imported.

**Recommended action:** Delete `src/visualization/`. Confirm with grep first.

---

## 3. Refactoring Recommendations

### 3.1 Extract a Shared `BaseStore` for MySQL UPSERT Logic

**Priority: HIGH**

`PredictionStore`, `TuningStore`, `FeatureStore`, and `EvaluationStore` all repeat the same pattern:

```python
with engine.begin() as conn:
    conn.execute(text("INSERT INTO ... VALUES ... ON DUPLICATE KEY UPDATE ..."), rows)
```

Each duplicates connection management, error logging, and retry logic independently.

**Recommendation:** Extract a `BaseStore` in `src/utils/store.py`:

```python
class BaseStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._logger = get_logger(self.__class__.__name__)

    def _execute(self, stmt: str, params: list[dict] | dict) -> int:
        with self.engine.begin() as conn:
            result = conn.execute(text(stmt), params)
            return result.rowcount
```

Each domain store inherits `BaseStore` and only defines its SQL templates. This reduces ~120 lines of repeated boilerplate across four files.

---

### 3.2 Introduce a `ModelSpec` Registry

**Priority: HIGH**

`src/training/models.py` and `src/tuning/search_spaces.py` both know about the same 10 models but they are coupled by string matching (`if name == "XGBoost": ...`). Adding a new model requires changes in two files with no enforcement that both stay in sync.

**Recommendation:** Extend `ModelSpec` with an optional `search_space` field:

```python
@dataclass
class ModelSpec:
    name: str
    estimator_class: type
    default_params: dict
    mlflow_flavor: str
    supports_early_stopping: bool = False
    search_space: Callable[[optuna.Trial], BaseEstimator] | None = None
```

Move the search space functions from `search_spaces.py` into the spec definition. `TuningObjective` reads `spec.search_space(trial)` directly. Result: adding a new model means touching one object, not two files.

---

### 3.3 Unify `MLflowManager` Instantiation

**Priority: MEDIUM**

`MLflowManager` is constructed in at least four places with slightly different patterns:

- `src/cli/commands/train.py` — constructs it from Hydra config
- `src/cli/commands/evaluate.py` — same
- `src/prediction/inference_logger.py` — constructs a _second_ `MLflowManager` for the inference experiment
- `src/api/main.py` (lifespan) — constructs it from `MLflowConfig.from_hydra(cfg.mlflow)`

**Recommendation:** Add a factory function `MLflowManager.from_config(cfg: DictConfig) -> MLflowManager` and use it everywhere. This also makes it trivial to swap in a mock in tests:

```python
@classmethod
def from_config(cls, cfg: DictConfig) -> "MLflowManager":
    return cls(MLflowConfig.from_hydra(cfg))
```

---

### 3.4 Move Prediction Period Defaulting to Config

**Priority: MEDIUM**

`PredictionPipeline._resolve_prediction_period()` hardcodes:

```python
future = date.today() + timedelta(days=32)
```

The magic number `32` (enough days to always land in the next month) is not documented and will surprise maintainers.

**Recommendation:** Expose it as `prediction.horizon_days` in `config/prediction.yaml` (currently `horizon_days: 90` is already there for a different purpose — add `next_month_offset_days: 32` alongside it) and read it from config:

```python
offset_days = cfg.prediction.get("next_month_offset_days", 32)
future = date.today() + timedelta(days=offset_days)
```

---

### 3.5 Standardise Run ID Format Across All Stores

**Priority: MEDIUM**

The `training_metrics.run_id` column stores strings like `"20240615T143201_XGBoost"`. The `monthly_predictions.run_id` FK references this. But `InferenceLogger` generates inference run IDs as `"20250301T120000"` (no algorithm suffix). The two formats are inconsistent — a developer reading the schema cannot tell which table a run_id came from.

**Recommendation:** Define a `RunId` utility in `src/utils/run_id.py`:

```python
def training_run_id(algorithm: str) -> str:
    ts = datetime.now().strftime("%Y%m%dT%H%M%S")
    return f"{ts}_{algorithm}"

def inference_run_id() -> str:
    ts = datetime.now().strftime("%Y%m%dT%H%M%S")
    return f"INF_{ts}"
```

Import and use these from `MetricsStore`, `PredictionStore`, and `InferenceLogger`. The `INF_` prefix makes inference run IDs immediately distinguishable from training run IDs in the database.

---

### 3.6 Separate FastAPI Schema Types from Response Types

**Priority: LOW**

`src/api/models/responses.py` contains 10 Pydantic models that double as both internal data holders and API response types. Specifically, `BatchCustomerPrediction` is used both as an element of `BatchPredictResponse.predictions` and is passed directly from `PredictionResult` internals. This creates tight coupling: a change to `PredictionResult` forces a change to the API response schema.

**Recommendation:** Introduce a thin mapping layer in the router:

```python
# In src/api/routers/predict.py
from src.prediction.pipeline import PredictionResult
from src.api.models.responses import BatchCustomerPrediction

def _to_batch_item(customer_id: int, spend: float) -> BatchCustomerPrediction:
    return BatchCustomerPrediction(customer_id=customer_id, predicted_spend=round(spend, 2))
```

This keeps the API contract stable even if `PredictionResult`'s internal representation changes.

---

### 3.7 Add a `conftest.py` With Shared Fixtures

**Priority: LOW**

The test suite currently has no `conftest.py` at the root `tests/` level. Each integration test file that needs a database engine or a dummy `PredictionResult` will re-create it locally.

**Recommendation:** Create `tests/conftest.py` with:

```python
import pytest
from sqlalchemy import create_engine

@pytest.fixture(scope="session")
def test_engine():
    """SQLAlchemy engine pointed at bakewell_spend_test."""
    url = f"mysql+pymysql://{user}:{password}@localhost/bakewell_spend_test"
    engine = create_engine(url)
    yield engine
    engine.dispose()

@pytest.fixture
def sample_prediction_result():
    """Minimal PredictionResult for store/logger tests."""
    ...
```

Mark integration fixtures with `@pytest.mark.integration` so they're skipped when running `make test` (unit-only).

---

## 4. Verified Phase Deliverables

| Phase | Status | Notes |
|---|---|---|
| 1 — Scaffold | Complete | Orphaned dirs to delete (§2.1) |
| 2 — EDA | Complete | 9 report modules, all functional |
| 3 — Data Generation | Complete | Synthetic customers + orders |
| 4 — Feature Engineering | Complete | 17 features, leakage guard, FeatureStore |
| 5 — Model Training | Complete | 10 models, 5-fold CV, early stopping |
| 6 — HPO | Complete | Optuna TPE, nested MLflow runs, TuningStore |
| 7 — Evaluation | Complete | RMSE/MAE/MAPE/R², SHAP, HTML reports, auto-promote |
| 8 — Prediction Pipeline | Complete (129/131 checks) | 2 verified false positives |
| 9 — FastAPI Service | Complete (161/161 checks) | All endpoints, DI, degraded-mode startup |
| 10 — Dashboards | Complete (177/178 checks) | 1 verified false positive |
| 11 — Documentation | Complete | README, PROJECT_RULES, CONTRIBUTING, LICENSE |

---

## 5. Priority Order for Addressing Issues

1. Delete the 6 orphaned directories (`src/api/routes/`, `src/api/schemas/`, `src/models/`, `src/pipelines/`, `src/data/`, `src/database/`) — lowest risk, highest clarity gain.
2. Purge joblib from `src/utils/io.py` and `src/training/persistence.py` — enforces the no-joblib rule end-to-end.
3. Rename `src/training/evaluator.py` → `src/training/cv_metrics.py` — removes the confusing name collision.
4. Extract `BaseStore` — reduces boilerplate across four store classes.
5. Introduce `ModelSpec.search_space` — makes adding models a single-file change.
6. Standardise `RunId` format — makes the database readable without code knowledge.
7. Add `tests/conftest.py` — unblocks integration test development.
