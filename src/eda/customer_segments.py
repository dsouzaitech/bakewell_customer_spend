"""
src.eda.customer_segments
=========================
RFM-based customer segmentation analysis.

Pipeline
--------
1. Query completed transactions from MySQL → per-customer RFM aggregate.
2. Assign quartile scores (1–4) for Recency, Frequency, Monetary.
3. Map score combinations to standard RFM segment labels.
4. Generate:
   - Plotly scatter (Recency × Monetary, colour = Frequency).
   - Plotly treemap of segment sizes.
   - Seaborn pair plot of RFM dimensions.
   - Plotly bar chart of customer counts per segment.
   - Summary metrics table.

RFM Segment labels (standard mapping)
--------------------------------------
Champions, Loyal Customers, Potential Loyalists, Recent Customers,
Promising, Needs Attention, About to Sleep, At Risk,
Can't Lose Them, Hibernating, Lost.

Output files
------------
``reports/figures/eda/segments_scatter.html``
``reports/figures/eda/segments_treemap.html``
``reports/figures/eda/segments_pairplot.png``
``reports/figures/eda/segments_bar.html``
``reports/metrics/eda/customer_segments.json``
``reports/metrics/eda/customer_segments.csv``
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
    build_summary_table,
    save_figure,
    sns_palette,
)

logger = get_logger(__name__)

_RFM_QUERY = text("""
    SELECT
        c.id                                            AS customer_id,
        DATEDIFF(CURDATE(), MAX(t.transaction_date))    AS recency_days,
        COUNT(t.id)                                     AS frequency,
        SUM(t.amount - t.discount_amount)               AS monetary
    FROM customers c
    INNER JOIN transactions t
           ON  t.customer_id = c.id
           AND t.status = 'completed'
    GROUP BY c.id
""")


def _assign_segment(row: pd.Series) -> str:
    """Map RFM quartile scores to a segment label."""
    r, f, m = int(row["r_score"]), int(row["f_score"]), int(row["m_score"])
    rfm = r * 100 + f * 10 + m

    if r >= 4 and f >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal Customers"
    if r >= 3 and f <= 2:
        return "Potential Loyalists"
    if r == 4 and f == 1:
        return "Recent Customers"
    if r == 3 and f == 1:
        return "Promising"
    if r == 2 and f >= 3:
        return "Needs Attention"
    if r == 2 and f <= 2:
        return "About to Sleep"
    if r == 1 and f >= 3:
        return "At Risk"
    if r == 1 and f == 4 and m == 4:
        return "Can't Lose Them"
    if r == 1 and f <= 2:
        return "Hibernating"
    return "Lost"


def run(
    db: Session,
    figures_dir: Path,
    metrics_dir: Path,
) -> EDAResult:
    """
    Run RFM customer segmentation analysis.

    Parameters
    ----------
    db / figures_dir / metrics_dir:
        Session, figure output dir, metrics output dir.

    Returns
    -------
    EDAResult
    """
    result = EDAResult(module="customer_segments")
    logger.info("Running customer segmentation (RFM)")

    try:
        rfm_df = pd.read_sql(_RFM_QUERY, db.bind)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001
        result.error = str(exc)
        logger.error("RFM query failed: {e}", e=exc)
        return result

    if rfm_df.empty:
        return handle_empty(result, figures_dir / "segments_scatter",
                            "No completed transactions found for RFM analysis.")

    # ── Compute quartile scores ───────────────────────────────────────────────
    rfm_df["recency_days"] = rfm_df["recency_days"].astype(float)
    rfm_df["frequency"]    = rfm_df["frequency"].astype(float)
    rfm_df["monetary"]     = rfm_df["monetary"].astype(float)

    # Recency: lower is better → reverse rank
    rfm_df["r_score"] = pd.qcut(rfm_df["recency_days"], q=4, labels=[4, 3, 2, 1], duplicates="drop")
    rfm_df["f_score"] = pd.qcut(rfm_df["frequency"].rank(method="first"), q=4, labels=[1, 2, 3, 4], duplicates="drop")
    rfm_df["m_score"] = pd.qcut(rfm_df["monetary"].rank(method="first"), q=4, labels=[1, 2, 3, 4], duplicates="drop")

    rfm_df["rfm_score"] = (
        rfm_df["r_score"].astype(int)
        + rfm_df["f_score"].astype(int)
        + rfm_df["m_score"].astype(int)
    )
    rfm_df["segment"] = rfm_df.apply(_assign_segment, axis=1)

    result.dataframes["rfm"] = rfm_df

    # ── Metrics ───────────────────────────────────────────────────────────────
    seg_counts = rfm_df["segment"].value_counts().to_dict()
    result.metrics["total_customers"] = len(rfm_df)
    result.metrics["segments"] = seg_counts
    result.metrics["avg_recency_days"] = round(float(rfm_df["recency_days"].mean()), 1)
    result.metrics["avg_frequency"] = round(float(rfm_df["frequency"].mean()), 1)
    result.metrics["avg_monetary"] = round(float(rfm_df["monetary"].mean()), 2)
    result.metrics["median_monetary"] = round(float(rfm_df["monetary"].median()), 2)

    # ── 1. Scatter: Recency × Monetary coloured by Frequency ─────────────────
    fig_scatter = px.scatter(
        rfm_df,
        x="recency_days",
        y="monetary",
        color="segment",
        size="frequency",
        size_max=18,
        hover_data=["customer_id", "frequency", "rfm_score"],
        color_discrete_sequence=BakewellTheme.PALETTE,
        title="Customer Segments: Recency vs Monetary (size = Frequency)",
        labels={"recency_days": "Recency (days)", "monetary": "Monetary (£)"},
        opacity=0.75,
    )
    fig_scatter.update_layout(legend_title="Segment")
    scatter_paths = save_figure(fig_scatter, figures_dir / "segments_scatter")
    result.figures.extend(scatter_paths)

    # ── 2. Treemap ────────────────────────────────────────────────────────────
    seg_summary = (
        rfm_df.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            avg_monetary=("monetary", "mean"),
            avg_recency=("recency_days", "mean"),
        )
        .reset_index()
    )
    fig_tree = px.treemap(
        seg_summary,
        path=["segment"],
        values="customers",
        color="avg_monetary",
        color_continuous_scale="Blues",
        title="Customer Segment Sizes (colour = avg. monetary value)",
        hover_data=["avg_monetary", "avg_recency"],
    )
    tree_paths = save_figure(fig_tree, figures_dir / "segments_treemap")
    result.figures.extend(tree_paths)

    # ── 3. Seaborn pair plot ──────────────────────────────────────────────────
    plot_df = rfm_df[["recency_days", "frequency", "monetary", "segment"]].copy()
    plot_df["monetary"] = np.log1p(plot_df["monetary"])
    plot_df["frequency"] = np.log1p(plot_df["frequency"])
    plot_df.rename(columns={"monetary": "log_monetary", "frequency": "log_frequency"}, inplace=True)

    unique_segs = plot_df["segment"].unique()
    palette = dict(zip(unique_segs, BakewellTheme.PALETTE[: len(unique_segs)]))

    pair_grid = sns.pairplot(
        plot_df,
        hue="segment",
        vars=["recency_days", "log_frequency", "log_monetary"],
        palette=palette,
        diag_kind="kde",
        plot_kws={"alpha": 0.5, "s": 20},
        corner=True,
    )
    pair_grid.figure.suptitle("RFM Pair Plot by Segment", y=1.01, fontsize=BakewellTheme.TITLE_SIZE)
    pair_paths = save_figure(pair_grid.figure, figures_dir / "segments_pairplot")
    result.figures.extend(pair_paths)

    # ── 4. Bar chart: customer count per segment ──────────────────────────────
    seg_bar = seg_summary.sort_values("customers", ascending=False)
    fig_bar = px.bar(
        seg_bar,
        x="segment",
        y="customers",
        color="avg_monetary",
        color_continuous_scale="Blues",
        text="customers",
        title="Customer Count by Segment",
        labels={"customers": "Customers", "segment": "Segment", "avg_monetary": "Avg £"},
    )
    fig_bar.update_traces(textposition="outside")
    bar_paths = save_figure(fig_bar, figures_dir / "segments_bar")
    result.figures.extend(bar_paths)

    # ── 5. Summary table ──────────────────────────────────────────────────────
    seg_summary["avg_monetary"] = seg_summary["avg_monetary"].round(2)
    seg_summary["avg_recency"] = seg_summary["avg_recency"].round(1)
    tbl_fig = build_summary_table(
        seg_summary.sort_values("customers", ascending=False),
        title="RFM Segment Summary",
        highlight_col="customers",
    )
    tbl_paths = save_figure(tbl_fig, figures_dir / "segments_table")
    result.figures.extend(tbl_paths)

    # ── Persist ───────────────────────────────────────────────────────────────
    result.save_metrics_json(metrics_dir / "customer_segments.json")
    result.save_dataframe_csv("rfm", metrics_dir / "customer_segments.csv")

    logger.success(
        "Customer segmentation complete: {n} customers → {s} segments",
        n=result.metrics["total_customers"],
        s=len(seg_counts),
    )
    return result
