"""
src.dashboard.data.mlflow_data
================================
MLflow data-fetching layer for the dashboard.

All functions return plain Python dicts or ``pd.DataFrame``s.
Every call is guarded — a missing experiment or empty registry returns
an empty structure rather than raising.

Data sources:
    MlflowClient.search_experiments()
    MlflowClient.search_runs()
    MlflowClient.search_registered_models()
    MlflowClient.get_latest_versions()
"""

from __future__ import annotations

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


def _get_client(tracking_uri: str):
    from mlflow.tracking import MlflowClient
    return MlflowClient(tracking_uri=tracking_uri)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def get_experiments(tracking_uri: str) -> pd.DataFrame:
    """Return all MLflow experiments as a DataFrame."""
    try:
        client = _get_client(tracking_uri)
        exps = client.search_experiments()
        rows = []
        for e in exps:
            rows.append({
                "experiment_id":    e.experiment_id,
                "name":             e.name,
                "artifact_location": e.artifact_location or "",
                "lifecycle_stage":  e.lifecycle_stage,
            })
        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["experiment_id", "name", "artifact_location", "lifecycle_stage"]
        )
    except Exception as exc:
        logger.warning("[Dashboard.mlflow] get_experiments failed: {e}", e=exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Training history (runs)
# ---------------------------------------------------------------------------


def get_training_history(tracking_uri: str, max_results: int = 200) -> pd.DataFrame:
    """
    Return all runs from the training experiment as a DataFrame.

    Columns: run_id, run_name, status, start_time, duration_s,
             algorithm, rmse_test, mae_test, r2_test, n_features.
    """
    try:
        client = _get_client(tracking_uri)
        exps = client.search_experiments()
        training_exp_ids = [
            e.experiment_id for e in exps
            if "spend-intelligence" in e.name or "training" in e.name.lower()
        ]
        if not training_exp_ids:
            training_exp_ids = [e.experiment_id for e in exps
                                 if e.name != "Default"][:1]

        if not training_exp_ids:
            return pd.DataFrame()

        runs = client.search_runs(
            experiment_ids=training_exp_ids,
            max_results=max_results,
            order_by=["start_time DESC"],
        )
        rows = []
        for r in runs:
            duration = None
            if r.info.start_time and r.info.end_time:
                duration = (r.info.end_time - r.info.start_time) / 1000
            rows.append({
                "run_id":       r.info.run_id,
                "run_name":     r.info.run_name or "",
                "status":       r.info.status,
                "start_time":   pd.Timestamp(r.info.start_time, unit="ms") if r.info.start_time else None,
                "duration_s":   duration,
                "algorithm":    r.data.tags.get("algorithm", r.data.params.get("algorithm", "")),
                "rmse_test":    _float(r.data.metrics.get("rmse_test") or r.data.metrics.get("cv_rmse")),
                "mae_test":     _float(r.data.metrics.get("mae_test")  or r.data.metrics.get("cv_mae")),
                "r2_test":      _float(r.data.metrics.get("r2_test")   or r.data.metrics.get("cv_r2")),
                "n_features":   _int(r.data.params.get("n_features")),
                "n_estimators": _int(r.data.params.get("n_estimators")),
            })
        return pd.DataFrame(rows)
    except Exception as exc:
        logger.warning("[Dashboard.mlflow] get_training_history failed: {e}", e=exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Registered models
# ---------------------------------------------------------------------------


def get_registered_models(tracking_uri: str) -> pd.DataFrame:
    """Return all registered models and their latest version per stage."""
    try:
        client = _get_client(tracking_uri)
        models = client.search_registered_models()
        rows = []
        for m in models:
            for v in m.latest_versions:
                rows.append({
                    "model_name":       m.name,
                    "version":          v.version,
                    "stage":            v.current_stage,
                    "status":           v.status,
                    "run_id":           v.run_id,
                    "creation_timestamp": pd.Timestamp(v.creation_timestamp, unit="ms")
                        if v.creation_timestamp else None,
                    "description":      v.description or "",
                })
        return pd.DataFrame(rows) if rows else pd.DataFrame()
    except Exception as exc:
        logger.warning("[Dashboard.mlflow] get_registered_models failed: {e}", e=exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Model versions
# ---------------------------------------------------------------------------


def get_model_versions(tracking_uri: str, model_name: str) -> pd.DataFrame:
    """Return all versions of a specific registered model."""
    try:
        client = _get_client(tracking_uri)
        versions = client.search_model_versions(f"name='{model_name}'")
        rows = []
        for v in versions:
            # Pull metrics from the source run
            metrics: dict = {}
            try:
                run = client.get_run(v.run_id)
                metrics = {
                    "rmse":      _float(run.data.metrics.get("rmse_test") or run.data.metrics.get("cv_rmse")),
                    "mae":       _float(run.data.metrics.get("mae_test")  or run.data.metrics.get("cv_mae")),
                    "r2":        _float(run.data.metrics.get("r2_test")   or run.data.metrics.get("cv_r2")),
                    "algorithm": run.data.tags.get("algorithm", ""),
                }
            except Exception:
                pass
            rows.append({
                "version":   v.version,
                "stage":     v.current_stage,
                "status":    v.status,
                "run_id":    v.run_id,
                "created_at": pd.Timestamp(v.creation_timestamp, unit="ms")
                    if v.creation_timestamp else None,
                **metrics,
            })
        return pd.DataFrame(rows) if rows else pd.DataFrame()
    except Exception as exc:
        logger.warning("[Dashboard.mlflow] get_model_versions failed: {e}", e=exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Model comparison (evaluation runs)
# ---------------------------------------------------------------------------


def get_model_comparison(tracking_uri: str) -> pd.DataFrame:
    """
    Return per-model RMSE/MAE/R2 from the evaluation experiment.
    Falls back to training experiment if evaluation experiment is absent.
    """
    try:
        client = _get_client(tracking_uri)
        exps = client.search_experiments()
        eval_exp_ids = [
            e.experiment_id for e in exps
            if "evaluation" in e.name.lower()
        ]
        if not eval_exp_ids:
            eval_exp_ids = [e.experiment_id for e in exps
                            if e.name != "Default"][:2]
        if not eval_exp_ids:
            return pd.DataFrame()

        runs = client.search_runs(
            experiment_ids=eval_exp_ids,
            max_results=500,
            order_by=["metrics.rmse_test ASC"],
        )
        rows = []
        for r in runs:
            rmse = _float(r.data.metrics.get("rmse_test") or r.data.metrics.get("rmse"))
            if rmse is None:
                continue
            rows.append({
                "run_id":    r.info.run_id,
                "run_name":  r.info.run_name or "",
                "algorithm": r.data.tags.get("algorithm", r.data.params.get("algorithm", "Unknown")),
                "rmse":      rmse,
                "mae":       _float(r.data.metrics.get("mae_test") or r.data.metrics.get("mae")),
                "r2":        _float(r.data.metrics.get("r2_test")  or r.data.metrics.get("r2")),
                "mape":      _float(r.data.metrics.get("mape")),
                "split":     r.data.tags.get("split", "test"),
            })
        return pd.DataFrame(rows)
    except Exception as exc:
        logger.warning("[Dashboard.mlflow] get_model_comparison failed: {e}", e=exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Best-performing model
# ---------------------------------------------------------------------------


def get_best_model(tracking_uri: str, metric: str = "rmse") -> dict:
    """Return a dict describing the best model by the given metric."""
    df = get_model_comparison(tracking_uri)
    if df.empty or metric not in df.columns:
        return {}
    ascending = metric in {"rmse", "mae", "mape"}
    best = df.sort_values(metric, ascending=ascending).iloc[0]
    return best.to_dict()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _float(v) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _int(v) -> int | None:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None
