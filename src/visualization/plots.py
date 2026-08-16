"""
src.visualization.plots
=======================
Reusable plotting utilities for customer spend analysis.

All functions return a ``matplotlib.figure.Figure`` *or* a
``plotly.graph_objects.Figure`` depending on the ``backend`` parameter, so
callers can choose between static (Matplotlib/Seaborn) and interactive
(Plotly) outputs without changing business logic.

Figures are never displayed inside this module — callers are responsible for
calling ``.show()`` or saving via :func:`save_figure`.

Convention
----------
- Every function accepts a ``title`` kwarg for easy labelling.
- All Matplotlib figures use the ``seaborn-v0_8-darkgrid`` style by default.
- All Plotly figures use the ``plotly_white`` template.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Apply default Matplotlib style at module import time.
plt.style.use("seaborn-v0_8-darkgrid")

BackendType = Literal["matplotlib", "plotly"]


# ──────────────────────────────────────────────────────────────────────────────
# Revenue / spend charts
# ──────────────────────────────────────────────────────────────────────────────


def plot_monthly_revenue(
    df: pd.DataFrame,
    x_col: str = "month",
    y_col: str = "total_revenue",
    backend: BackendType = "plotly",
    title: str = "Monthly Revenue Trend",
) -> go.Figure | plt.Figure:
    """
    Line chart of monthly revenue over time.

    Parameters
    ----------
    df:
        DataFrame with at least ``x_col`` and ``y_col`` columns.
    x_col:
        Column name for the x-axis (time dimension).
    y_col:
        Column name for the y-axis (revenue metric).
    backend:
        ``"plotly"`` for interactive HTML charts, ``"matplotlib"`` for static.
    title:
        Chart title.

    Returns
    -------
    plotly.graph_objects.Figure | matplotlib.figure.Figure
    """
    if backend == "plotly":
        fig = px.line(
            df,
            x=x_col,
            y=y_col,
            title=title,
            template="plotly_white",
            markers=True,
        )
        fig.update_layout(xaxis_title=x_col.replace("_", " ").title(),
                          yaxis_title="Revenue (£)")
        return fig

    # Matplotlib fallback
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df[x_col], df[y_col], marker="o")
    ax.set_title(title)
    ax.set_xlabel(x_col.replace("_", " ").title())
    ax.set_ylabel("Revenue (£)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig


def plot_spend_distribution(
    df: pd.DataFrame,
    col: str = "total_spend",
    backend: BackendType = "plotly",
    title: str = "Customer Spend Distribution",
) -> go.Figure | plt.Figure:
    """
    Histogram of the customer spend distribution.

    Parameters
    ----------
    df:
        DataFrame containing the spend column.
    col:
        Column to plot.
    backend:
        Rendering backend.
    title:
        Chart title.
    """
    if backend == "plotly":
        fig = px.histogram(
            df,
            x=col,
            nbins=50,
            title=title,
            template="plotly_white",
        )
        fig.update_layout(xaxis_title="Spend (£)", yaxis_title="Count")
        return fig

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df[col], bins=50, kde=True, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Spend (£)")
    plt.tight_layout()
    return fig


def plot_feature_importance(
    importances: pd.Series,
    top_n: int = 20,
    backend: BackendType = "plotly",
    title: str = "Feature Importances",
) -> go.Figure | plt.Figure:
    """
    Horizontal bar chart of the top-N model feature importances.

    Parameters
    ----------
    importances:
        A :class:`~pandas.Series` with feature names as index and importance
        scores as values.
    top_n:
        Number of top features to display.
    backend:
        Rendering backend.
    title:
        Chart title.
    """
    top = importances.nlargest(top_n).sort_values()
    feat_df = pd.DataFrame({"feature": top.index, "importance": top.values})

    if backend == "plotly":
        fig = px.bar(
            feat_df,
            x="importance",
            y="feature",
            orientation="h",
            title=title,
            template="plotly_white",
        )
        return fig

    fig, ax = plt.subplots(figsize=(10, max(5, top_n // 2)))
    ax.barh(feat_df["feature"], feat_df["importance"])
    ax.set_title(title)
    ax.set_xlabel("Importance")
    plt.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Persistence helper
# ──────────────────────────────────────────────────────────────────────────────


def save_figure(
    fig: go.Figure | plt.Figure,
    path: Path | str,
    width: int = 1200,
    height: int = 600,
) -> None:
    """
    Save a figure to disk.

    Supports PNG/SVG for Matplotlib figures and HTML/PNG for Plotly figures.
    The output format is inferred from the file extension.

    Parameters
    ----------
    fig:
        A Matplotlib or Plotly figure.
    path:
        Destination file path.
    width:
        Image width in pixels (Plotly only).
    height:
        Image height in pixels (Plotly only).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(fig, go.Figure):
        if path.suffix == ".html":
            fig.write_html(str(path))
        else:
            fig.write_image(str(path), width=width, height=height)
    else:
        fig.savefig(path, dpi=150, bbox_inches="tight")

    logger.info("Saved figure: {path}", path=path)
