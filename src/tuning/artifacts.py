"""
src.tuning.artifacts
=====================
Matplotlib / Optuna visualization helpers for tuning artifacts.

All functions return a Matplotlib ``Figure`` (never show/save inline).
Callers pass the figure to :class:`~src.mlflow.artifact_logger.ArtifactLogger`
for storage as an MLflow artifact.

Available helpers
-----------------
plot_optimization_history(study)
    Scatter of trial RMSE over time with a running-best line overlay.

plot_feature_importance(importance_dict, top_n=25)
    Horizontal bar chart of top-N feature importances.

plot_learning_curves(fold_results)
    Per-fold train vs. validation RMSE across folds.

plot_param_importances(study, top_n=15)
    Optuna built-in hyperparameter importance (fANOVA).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import optuna


def plot_optimization_history(study: Any) -> "plt.Figure":
    """
    Scatter of trial RMSE over time + running-best overlay.

    Parameters
    ----------
    study:
        Completed ``optuna.Study`` object.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    import numpy as np

    trials = [t for t in study.trials if t.value is not None]
    if not trials:
        fig, ax = plt.subplots()
        ax.set_title("No completed trials")
        return fig

    numbers = [t.number for t in trials]
    values = [t.value for t in trials]
    best_so_far = [min(values[: i + 1]) for i in range(len(values))]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(numbers, values, alpha=0.5, s=20, label="Trial RMSE", color="#3498db")
    ax.plot(numbers, best_so_far, color="#e74c3c", linewidth=2, label="Best so far")
    ax.set_xlabel("Trial number")
    ax.set_ylabel("CV RMSE")
    ax.set_title(f"Optimization History — {study.study_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_feature_importance(
    importance: dict[str, float],
    top_n: int = 25,
    title: str = "Feature Importances",
) -> "plt.Figure":
    """
    Horizontal bar chart of top-N feature importances.

    Parameters
    ----------
    importance:
        Dict mapping feature_name -> importance_score.
    top_n:
        Maximum number of features to display.
    title:
        Chart title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    sorted_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
    if not sorted_items:
        fig, ax = plt.subplots()
        ax.set_title("No feature importances available")
        return fig

    names = [k for k, _ in sorted_items]
    scores = [v for _, v in sorted_items]
    y_pos = range(len(names))

    fig_height = max(5, len(names) * 0.35)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    bars = ax.barh(list(y_pos), scores, color="#2ecc71", alpha=0.8)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Importance Score")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_learning_curves(
    fold_results: list[Any],
    model_name: str = "Model",
) -> "plt.Figure":
    """
    Per-fold train vs. validation RMSE line chart.

    Parameters
    ----------
    fold_results:
        List of :class:`~src.training.trainer.FoldResult` objects.
    model_name:
        Used in the chart title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    if not fold_results:
        fig, ax = plt.subplots()
        ax.set_title("No fold results")
        return fig

    folds = [fr.fold for fr in fold_results]
    train_rmses = [fr.rmse_train for fr in fold_results]
    val_rmses = [fr.rmse_val for fr in fold_results]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(folds, train_rmses, marker="o", label="Train RMSE", color="#3498db")
    ax.plot(folds, val_rmses, marker="s", label="Val RMSE", color="#e74c3c")
    ax.set_xlabel("Fold")
    ax.set_ylabel("RMSE")
    ax.set_title(f"CV Learning Curves — {model_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(folds)
    fig.tight_layout()
    return fig


def plot_param_importances(study: Any, top_n: int = 15) -> "plt.Figure":
    """
    Optuna hyperparameter importance (fANOVA) as a horizontal bar chart.

    Requires ``optuna.importance`` which depends on ``scikit-learn``.

    Parameters
    ----------
    study:
        Completed ``optuna.Study`` with >= 2 trials.
    top_n:
        Max parameters to display.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    try:
        from optuna.importance import get_param_importances
        importance = get_param_importances(study)
    except Exception:
        # Fall back to empty chart if insufficient trials
        fig, ax = plt.subplots()
        ax.set_title("Param importance (insufficient data)")
        return fig

    items = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
    if not items:
        fig, ax = plt.subplots()
        ax.set_title("Param importance (no data)")
        return fig

    names = [k for k, _ in items]
    scores = [v for _, v in items]
    y_pos = range(len(names))

    fig, ax = plt.subplots(figsize=(9, max(4, len(names) * 0.4)))
    ax.barh(list(y_pos), scores, color="#9b59b6", alpha=0.8)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Importance (fANOVA)")
    ax.set_title(f"Hyperparameter Importance — {study.study_name}")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def extract_feature_importance(model: Any, feature_names: list[str]) -> dict[str, float]:
    """
    Extract feature importances from any fitted estimator.

    Handles: sklearn tree ensembles, XGBoost, LightGBM, CatBoost.

    Parameters
    ----------
    model:
        Fitted estimator.
    feature_names:
        Ordered list of feature names.

    Returns
    -------
    dict mapping feature_name -> importance_score (not normalized)
    """
    importances: list[float] | None = None

    # sklearn attribute (RF, ExtraTrees, GBM)
    if hasattr(model, "feature_importances_"):
        importances = list(model.feature_importances_)

    # XGBoost
    elif hasattr(model, "get_score"):
        try:
            score_dict = model.get_score(importance_type="gain")
            return score_dict
        except Exception:
            pass

    # LightGBM
    elif hasattr(model, "feature_importance"):
        try:
            importances = list(model.feature_importance(importance_type="gain"))
        except Exception:
            pass

    # CatBoost
    elif hasattr(model, "get_feature_importance"):
        try:
            importances = list(model.get_feature_importance())
        except Exception:
            pass

    if importances is not None and len(importances) == len(feature_names):
        return dict(zip(feature_names, importances))

    return {}
