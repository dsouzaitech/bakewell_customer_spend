"""
src.eda.outliers
================
Outlier detection on transaction amounts and order values.

Methods applied
---------------
IQR (Interquartile Range)
    Flags values outside ``[Q1 - 1.5×IQR, Q3 + 1.5×IQR]``.
Z-Score
    Flags values with ``|z| > 3``.
Both flags are combined: a row is an outlier if either method flags it.

Charts produced
---------------
1. Plotly box — transaction amount distribution with outlier overlay.
2. Seaborn violin — AOV by acquisition channel with outlier scatter.
3. Plotly histogram — amount with IQR fence lines.
4. Plotly scatter — outlier transactions over time.
5. Summary table — top 20 outlier transactions.

Output files
------------
``reports/figures/eda/outliers_boxplot.html``
``reports/figures/eda/outliers_violin.png``
``reports/figures/eda/outliers_histogram.html``
``reports/figures/eda/outliers_timeseries.html``
``reports/metrics/eda/outliers.json``
``reports/metrics/eda/outliers.csv``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from scipy import stats
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.eda.base import EDAResult, handle_empty
from src.utils.logging import get_logger
from src.visualization.utils import (
    BakewellTheme,
    FigureFactory,
    build_summary_table,
    save_figure,
)

logger = get_logger(__name__)

_TRANSACTIONS_QUERY = text("""
    SELECT
        t.id,
        t.customer_id,
        t.transaction_date,
        t.amount,
        t.discount_amount,
        t.amount - t.discount_amount           AS net_amount,
        t.quantity,
        t.channel,
        t.status,
        c.acquisition_channel
    FROM transactions t
    INNER JOIN customers c ON c.id = t.customer_id
    WHERE t.status = 'completed'
    ORDER BY t.transaction_date DESC
    LIMIT 50000
""")


def _iqr_bounds(series: pd.Series) -> tuple[float, float]:
    """Return IQR lower and upper fence values."""
    q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def run(
    db: Session,
    figures_dir: Path,
    metrics_dir: Path,
) -> EDAResult:
    """Run outlier detection analysis."""
    result = EDAResult(module="outliers")
    logger.info("Running outlier detection")

    try:
        df = pd.read_sql(_TRANSACTIONS_QUERY, db.bind)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001
        result.error = str(exc)
        return result

    if df.empty:
        return handle_empty(result, figures_dir / "outliers_boxplot",
                            "No completed transactions found for outlier analysis.")

    df["amount"]      = df["amount"].astype(float)
    df["net_amount"]  = df["net_amount"].astype(float)
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])

    # ── Outlier flags ─────────────────────────────────────────────────────────
    low_iqr, high_iqr = _iqr_bounds(df["net_amount"])
    df["iqr_outlier"] = (df["net_amount"] < low_iqr) | (df["net_amount"] > high_iqr)

    z_scores = np.abs(stats.zscore(df["net_amount"].dropna()))
    df_valid_idx = df["net_amount"].dropna().index
    df.loc[df_valid_idx, "z_score"] = z_scores
    df["z_outlier"] = df["z_score"].fillna(0) > 3

    df["is_outlier"] = df["iqr_outlier"] | df["z_outlier"]
    outliers = df[df["is_outlier"]].copy()

    # ── Metrics ───────────────────────────────────────────────────────────────
    result.metrics["total_transactions"]    = len(df)
    result.metrics["iqr_outliers"]          = int(df["iqr_outlier"].sum())
    result.metrics["z_score_outliers"]      = int(df["z_outlier"].sum())
    result.metrics["total_outliers"]        = int(df["is_outlier"].sum())
    result.metrics["outlier_rate_pct"]      = round(100 * len(outliers) / len(df), 3)
    result.metrics["iqr_lower_fence"]       = round(low_iqr, 2)
    result.metrics["iqr_upper_fence"]       = round(high_iqr, 2)
    result.metrics["outlier_value_sum"]     = round(float(outliers["net_amount"].sum()), 2)
    result.metrics["outlier_max_amount"]    = round(float(outliers["net_amount"].max()), 2) if not outliers.empty else 0
    result.metrics["p99_amount"]            = round(float(df["net_amount"].quantile(0.99)), 2)
    result.dataframes["outliers"] = outliers

    # ── 1. Plotly box plot ────────────────────────────────────────────────────
    fig_box = go.Figure()
    fig_box.add_trace(go.Box(
        y=df["net_amount"],
        name="Net Amount",
        marker_color=BakewellTheme.PALETTE[0],
        boxpoints="outliers",
        jitter=0.3,
        pointpos=-1.8,
        marker=dict(opacity=0.4, size=4),
        line_width=2,
    ))
    fig_box.update_layout(
        title="Transaction Net Amount Distribution (Box Plot)",
        yaxis_title="Net Amount (£)",
        showlegend=False,
    )
    result.figures.extend(save_figure(fig_box, figures_dir / "outliers_boxplot"))

    # ── 2. Seaborn violin by channel ──────────────────────────────────────────
    channel_counts = df["acquisition_channel"].value_counts()
    top_channels = channel_counts.index[:6].tolist()
    df_violin = df[df["acquisition_channel"].isin(top_channels)].copy()

    if not df_violin.empty:
        fig_vln, ax = FigureFactory.matplotlib("Net Amount by Acquisition Channel", figsize=(14, 7))
        sns.violinplot(
            data=df_violin,
            x="acquisition_channel",
            y="net_amount",
            palette=BakewellTheme.PALETTE[:len(top_channels)],
            ax=ax,
            inner="quartile",
            cut=0,
        )
        # Overlay outliers as strip
        sns.stripplot(
            data=df_violin[df_violin["is_outlier"]],
            x="acquisition_channel",
            y="net_amount",
            ax=ax,
            color=BakewellTheme.PALETTE[3],
            size=4,
            alpha=0.6,
            label="Outlier",
        )
        ax.set_xlabel("Acquisition Channel")
        ax.set_ylabel("Net Amount (£)")
        plt.xticks(rotation=20)
        plt.tight_layout()
        result.figures.extend(save_figure(fig_vln, figures_dir / "outliers_violin.png"))

    # ── 3. Plotly histogram with IQR fences ───────────────────────────────────
    # Cap display at 99.5th percentile for readability
    cap = float(df["net_amount"].quantile(0.995))
    df_hist = df[df["net_amount"] <= cap]

    fig_hist = px.histogram(
        df_hist,
        x="net_amount",
        nbins=60,
        title="Transaction Amount Distribution (IQR fences shown)",
        color_discrete_sequence=[BakewellTheme.PALETTE[0]],
        labels={"net_amount": "Net Amount (£)"},
        opacity=0.75,
    )
    for fence, label, colour in [
        (low_iqr, "IQR Lower", BakewellTheme.PALETTE[2]),
        (high_iqr, "IQR Upper", BakewellTheme.PALETTE[3]),
    ]:
        if low_iqr <= fence <= cap:
            fig_hist.add_vline(
                x=fence,
                line_dash="dash",
                line_color=colour,
                annotation_text=label,
                annotation_position="top right",
            )
    result.figures.extend(save_figure(fig_hist, figures_dir / "outliers_histogram"))

    # ── 4. Outlier transactions over time ─────────────────────────────────────
    if not outliers.empty:
        fig_ts = px.scatter(
            outliers,
            x="transaction_date",
            y="net_amount",
            color="acquisition_channel",
            size="net_amount",
            size_max=20,
            opacity=0.7,
            color_discrete_sequence=BakewellTheme.PALETTE,
            title="Outlier Transactions Over Time",
            labels={"transaction_date": "Date", "net_amount": "Net Amount (£)"},
            hover_data=["customer_id", "channel"],
        )
        result.figures.extend(save_figure(fig_ts, figures_dir / "outliers_timeseries"))

    # ── 5. Summary table — top 20 outliers ───────────────────────────────────
    top_out = outliers.nlargest(20, "net_amount")[
        ["id", "customer_id", "transaction_date", "net_amount", "channel", "z_score"]
    ].copy()
    top_out["net_amount"] = top_out["net_amount"].round(2)
    top_out["z_score"]    = top_out["z_score"].round(2)
    tbl_fig = build_summary_table(top_out, title="Top 20 Outlier Transactions", highlight_col="net_amount")
    result.figures.extend(save_figure(tbl_fig, figures_dir / "outliers_table"))

    result.save_metrics_json(metrics_dir / "outliers.json")
    result.save_dataframe_csv("outliers", metrics_dir / "outliers.csv")

    logger.success(
        "Outlier detection complete: {n} outliers ({rate:.2f}%) out of {total}",
        n=result.metrics["total_outliers"],
        rate=result.metrics["outlier_rate_pct"],
        total=result.metrics["total_transactions"],
    )
    return result
