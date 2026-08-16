"""
src.evaluation.plots
=====================
Matplotlib visualization helpers for Phase 7 model evaluation.

All functions return a Matplotlib ``Figure`` (never show or save inline).
Callers are responsible for saving / logging the figure and calling
``plt.close(fig)`` to free memory.

Available functions
-------------------
plot_residuals(y_true, y_pred, model_name)
    Scatter of predicted values vs. residuals with a zero-reference line.

plot_pred_vs_actual(y_true, y_pred, model_name)
    Scatter of actual vs. predicted with a 45-degree identity line.

plot_error_distribution(y_true, y_pred, model_name)
    Histogram + KDE of residuals (actual - predicted).

plot_model_comparison(metrics_list, metric)
    Horizontal bar chart comparing all evaluated models on a chosen metric.

plot_model_comparison_table(records)
    Multi-metric bar chart grid (RMSE, MAE, R2).
"""

from __future__ import annotations

from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Individual model plots
# ---------------------------------------------------------------------------


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    dpi: int = 150,
) -> Any:
    """
    Residuals vs. predicted value scatter plot.

    Parameters
    ----------
    y_true:      Ground-truth values.
    y_pred:      Model predictions.
    model_name:  Chart title prefix.
    dpi:         Output resolution.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    residuals = np.asarray(y_true) - np.asarray(y_pred)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=dpi)
    ax.scatter(y_pred, residuals, alpha=0.4, s=14, color="#3498db", edgecolors="none")
    ax.axhline(0, color="#e74c3c", linewidth=1.5, linestyle="--", label="Zero residual")
    ax.set_xlabel("Predicted value")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.set_title(f"Residual Plot — {model_name}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_pred_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    dpi: int = 150,
) -> Any:
    """
    Predicted vs. actual scatter with a perfect-prediction identity line.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())

    fig, ax = plt.subplots(figsize=(7, 7), dpi=dpi)
    ax.scatter(y_true, y_pred, alpha=0.4, s=14, color="#2ecc71", edgecolors="none")
    ax.plot([lo, hi], [lo, hi], color="#e74c3c", linewidth=1.5,
            linestyle="--", label="Perfect prediction")
    ax.set_xlabel("Actual value")
    ax.set_ylabel("Predicted value")
    ax.set_title(f"Predicted vs. Actual — {model_name}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_error_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    bins: int = 40,
    dpi: int = 150,
) -> Any:
    """
    Histogram + KDE of residuals (Actual - Predicted).

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    residuals = np.asarray(y_true) - np.asarray(y_pred)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=dpi)
    ax.hist(residuals, bins=bins, density=True, alpha=0.55,
            color="#9b59b6", edgecolor="white", linewidth=0.5, label="Histogram")

    # KDE overlay
    try:
        kde = gaussian_kde(residuals)
        x_range = np.linspace(residuals.min(), residuals.max(), 300)
        ax.plot(x_range, kde(x_range), color="#e74c3c", linewidth=2, label="KDE")
    except Exception:
        pass

    ax.axvline(0, color="#2c3e50", linewidth=1.2, linestyle="--", label="Zero error")
    ax.axvline(residuals.mean(), color="#f39c12", linewidth=1.2,
               linestyle=":", label=f"Mean ({residuals.mean():.2f})")
    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.set_ylabel("Density")
    ax.set_title(f"Error Distribution — {model_name}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Cross-model comparison
# ---------------------------------------------------------------------------


def plot_model_comparison(
    records: list[dict[str, Any]],
    metric: str = "rmse",
    split: str = "test",
    dpi: int = 150,
) -> Any:
    """
    Horizontal bar chart ranking all evaluated models on a single metric.

    Parameters
    ----------
    records:
        List of dicts with keys ``model_name`` and the chosen ``metric``.
    metric:
        One of ``"rmse"``, ``"mae"``, ``"mape"``, ``"r2"``.
    split:
        Label shown in the chart title.
    dpi:
        Output resolution.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    # Sort ascending for error metrics, descending for R2
    reverse = metric == "r2"
    valid = [r for r in records if r.get(metric) is not None]
    valid.sort(key=lambda r: r[metric], reverse=reverse)

    if not valid:
        fig, ax = plt.subplots(dpi=dpi)
        ax.set_title(f"No data for metric: {metric}")
        return fig

    names  = [r["model_name"] for r in valid]
    values = [r[metric] for r in valid]
    colors = ["#2ecc71" if i == 0 else "#3498db" for i in range(len(valid))]

    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.45)), dpi=dpi)
    bars = ax.barh(names, values, color=colors, alpha=0.85)
    ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(metric.upper())
    ax.set_title(f"Model Comparison — {metric.upper()} ({split} set)")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_model_comparison_grid(
    records: list[dict[str, Any]],
    split: str = "test",
    dpi: int = 130,
) -> Any:
    """
    2x2 grid comparing all models across RMSE, MAE, MAPE, and R2.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    metrics = [
        ("rmse", "RMSE", True),
        ("mae",  "MAE",  True),
        ("mape", "MAPE (%)", True),
        ("r2",   "R2",   False),
    ]
    names = [r["model_name"] for r in records]
    y_pos = range(len(names))

    fig, axes = plt.subplots(2, 2, figsize=(14, max(6, len(names) * 0.9)), dpi=dpi)
    fig.suptitle(f"Model Comparison — {split} set", fontsize=13, fontweight="bold")

    for ax, (key, label, lower_is_better) in zip(axes.flat, metrics):
        values = [r.get(key) for r in records]
        valid_vals = [v for v in values if v is not None]

        if not valid_vals:
            ax.set_title(f"{label} (no data)")
            ax.axis("off")
            continue

        # Rank: green for best, blue for rest
        if lower_is_better:
            best_idx = valid_vals.index(min(valid_vals))
        else:
            best_idx = valid_vals.index(max(valid_vals))
        colors = ["#2ecc71" if i == best_idx else "#3498db" for i in range(len(valid_vals))]
        safe_vals = [v if v is not None else 0.0 for v in values]

        bars = ax.barh(list(y_pos), safe_vals, color=colors, alpha=0.85)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=7)
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.2)

    fig.tight_layout()
    return fig
