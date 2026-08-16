"""
src.eda.correlation
===================
Feature correlation analysis.

Data sources (in priority order)
---------------------------------
1. ``customer_features`` table — richest pre-computed features.
2. Derived from ``transactions`` — if customer_features is empty.

Charts produced
---------------
1. Seaborn heatmap — full Pearson correlation matrix.
2. Plotly heatmap — interactive correlation matrix.
3. Seaborn clustermap — hierarchically clustered correlation matrix.
4. Plotly bar — top 20 feature pairs by absolute correlation.

Output files
------------
``reports/figures/eda/correlation_heatmap.png``
``reports/figures/eda/correlation_heatmap_plotly.html``
``reports/figures/eda/correlation_clustermap.png``
``reports/figures/eda/correlation_top_pairs.html``
``reports/metrics/eda/correlation.json``
``reports/metrics/eda/correlation_matrix.csv``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.eda.base import EDAResult, handle_empty
from src.utils.logging import get_logger
from src.visualization.utils import (
    BakewellTheme,
    FigureFactory,
    save_figure,
)

logger = get_logger(__name__)

_FEATURES_QUERY = text("""
    SELECT
        recency_days,
        frequency_30d,
        frequency_90d,
        frequency_365d,
        total_spend_30d,
        total_spend_90d,
        total_spend_365d,
        avg_order_value_90d,
        spend_per_day_365d,
        unique_categories_90d,
        discount_utilisation_rate,
        tenure_days,
        aov_vs_median_ratio,
        spend_percentile,
        rfm_recency_score,
        rfm_frequency_score,
        rfm_monetary_score
    FROM customer_features
    LIMIT 10000
""")

_DERIVED_QUERY = text("""
    SELECT
        DATEDIFF(CURDATE(), MAX(t.transaction_date))    AS recency_days,
        COUNT(t.id)                                     AS frequency,
        SUM(t.amount - t.discount_amount)               AS monetary,
        AVG(t.amount - t.discount_amount)               AS avg_order_value,
        SUM(t.discount_amount)
            / NULLIF(SUM(t.amount), 0)                  AS discount_rate
    FROM transactions t
    WHERE t.status = 'completed'
    GROUP BY t.customer_id
    LIMIT 10000
""")


def run(
    db: Session,
    figures_dir: Path,
    metrics_dir: Path,
) -> EDAResult:
    """Run correlation analysis."""
    result = EDAResult(module="correlation")
    logger.info("Running correlation analysis")

    # ── Load feature data ─────────────────────────────────────────────────────
    feat_df: pd.DataFrame | None = None
    try:
        feat_df = pd.read_sql(_FEATURES_QUERY, db.bind)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001
        result.warnings.append(f"customer_features query failed: {exc}")

    if feat_df is None or feat_df.empty:
        try:
            feat_df = pd.read_sql(_DERIVED_QUERY, db.bind)  # type: ignore[arg-type]
            result.warnings.append("Used derived transaction features (customer_features empty).")
        except Exception as exc:  # noqa: BLE001
            result.error = str(exc)
            return result

    if feat_df is None or feat_df.empty:
        return handle_empty(result, figures_dir / "correlation_heatmap",
                            "No feature data available for correlation analysis.")

    # Keep only numeric columns, drop near-constant columns
    num_df = feat_df.select_dtypes(include="number").dropna(axis=1, thresh=int(len(feat_df) * 0.5))
    num_df = num_df.loc[:, num_df.std() > 1e-6]

    if num_df.shape[1] < 2:
        return handle_empty(result, figures_dir / "correlation_heatmap",
                            "Not enough numeric features for correlation analysis.")

    corr_matrix = num_df.corr(method="pearson")
    result.dataframes["correlation_matrix"] = corr_matrix

    # ── Metrics ───────────────────────────────────────────────────────────────
    upper_tri = corr_matrix.where(np.triu(np.ones_like(corr_matrix, dtype=bool), k=1))
    flat = upper_tri.stack().reset_index()
    flat.columns = pd.Index(["feature_a", "feature_b", "correlation"])
    flat["abs_corr"] = flat["correlation"].abs()

    top_pairs = flat.nlargest(10, "abs_corr")
    result.metrics["features_analysed"]      = int(num_df.shape[1])
    result.metrics["samples"]                = int(len(num_df))
    result.metrics["high_corr_pairs_gt_08"]  = int((flat["abs_corr"] > 0.8).sum())
    result.metrics["top_correlated_pair"]    = (
        f"{top_pairs.iloc[0]['feature_a']} × {top_pairs.iloc[0]['feature_b']}"
        if len(top_pairs) > 0 else "N/A"
    )
    result.metrics["top_corr_value"]         = round(float(top_pairs.iloc[0]["correlation"]), 4) if len(top_pairs) > 0 else 0.0

    # ── 1. Seaborn heatmap ────────────────────────────────────────────────────
    n = corr_matrix.shape[0]
    fig_size = (max(10, n * 0.8), max(8, n * 0.7))
    fig_sns, ax = plt.subplots(figsize=fig_size)
    sns.heatmap(
        corr_matrix,
        ax=ax,
        cmap=BakewellTheme.DIV_PALETTE,
        annot=n <= 15,
        fmt=".2f",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.3,
        cbar_kws={"label": "Pearson r"},
        annot_kws={"size": 7},
        square=True,
    )
    ax.set_title("Feature Correlation Matrix (Pearson)", fontsize=BakewellTheme.TITLE_SIZE, pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    result.figures.extend(save_figure(fig_sns, figures_dir / "correlation_heatmap.png"))

    # ── 2. Plotly interactive heatmap ─────────────────────────────────────────
    fig_plotly = px.imshow(
        corr_matrix,
        color_continuous_scale=BakewellTheme.DIV_PALETTE,
        zmin=-1, zmax=1,
        title="Feature Correlation Matrix (Interactive)",
        aspect="auto",
        text_auto=".2f" if n <= 15 else False,
    )
    fig_plotly.update_layout(height=max(500, n * 35))
    result.figures.extend(save_figure(fig_plotly, figures_dir / "correlation_heatmap_plotly"))

    # ── 3. Seaborn clustermap ─────────────────────────────────────────────────
    try:
        cluster_grid = sns.clustermap(
            corr_matrix,
            cmap=BakewellTheme.DIV_PALETTE,
            vmin=-1, vmax=1,
            center=0,
            figsize=fig_size,
            annot=n <= 12,
            fmt=".2f",
            linewidths=0.2,
            method="ward",
        )
        cluster_grid.figure.suptitle(
            "Hierarchically Clustered Correlation Matrix",
            y=1.01,
            fontsize=BakewellTheme.TITLE_SIZE,
        )
        result.figures.extend(save_figure(cluster_grid.figure, figures_dir / "correlation_clustermap.png"))
    except Exception as exc:  # noqa: BLE001
        result.warnings.append(f"Clustermap failed: {exc}")

    # ── 4. Top correlated pairs bar ───────────────────────────────────────────
    top30 = flat.nlargest(30, "abs_corr").copy()
    top30["pair"] = top30["feature_a"] + " × " + top30["feature_b"]
    top30["colour"] = top30["correlation"].apply(lambda c: BakewellTheme.PALETTE[0] if c > 0 else BakewellTheme.PALETTE[3])
    fig_bar = px.bar(
        top30.sort_values("correlation"),
        x="correlation",
        y="pair",
        orientation="h",
        color="correlation",
        color_continuous_scale=BakewellTheme.DIV_PALETTE,
        title="Top 30 Feature Pairs by Absolute Correlation",
        labels={"correlation": "Pearson r", "pair": "Feature Pair"},
        range_color=[-1, 1],
    )
    fig_bar.update_layout(height=max(400, len(top30) * 20))
    result.figures.extend(save_figure(fig_bar, figures_dir / "correlation_top_pairs"))

    result.save_metrics_json(metrics_dir / "correlation.json")
    result.save_dataframe_csv("correlation_matrix", metrics_dir / "correlation_matrix.csv")

    logger.success(
        "Correlation analysis complete: {f} features, {hp} high-corr pairs",
        f=result.metrics["features_analysed"],
        hp=result.metrics["high_corr_pairs_gt_08"],
    )
    return result
