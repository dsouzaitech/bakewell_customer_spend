"""
src.eda.revenue
===============
Monthly revenue trend analysis.

Charts produced
---------------
1. Plotly line — monthly revenue with 3-month rolling average overlay.
2. Plotly grouped bar — month-on-month revenue by year (YoY comparison).
3. Plotly area — cumulative revenue over time.
4. Matplotlib bar — revenue by acquisition channel.
5. Seaborn box — monthly revenue distribution (variance across years).
6. Plotly summary table — monthly stats.

Output files
------------
``reports/figures/eda/revenue_monthly_trend.html``
``reports/figures/eda/revenue_yoy.html``
``reports/figures/eda/revenue_cumulative.html``
``reports/figures/eda/revenue_by_channel.png``
``reports/figures/eda/revenue_monthly_box.png``
``reports/metrics/eda/revenue.json``
``reports/metrics/eda/revenue_monthly.csv``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.eda.base import EDAResult, handle_empty
from src.utils.logging import get_logger
from src.visualization.utils import (
    BakewellTheme,
    FigureFactory,
    build_summary_table,
    format_currency_axis,
    save_figure,
)

logger = get_logger(__name__)

_MONTHLY_QUERY = text("""
    SELECT
        DATE_FORMAT(t.transaction_date, '%Y-%m-01')  AS month_start,
        YEAR(t.transaction_date)                      AS year,
        MONTH(t.transaction_date)                     AS month,
        COUNT(t.id)                                   AS transactions,
        COUNT(DISTINCT t.customer_id)                 AS unique_customers,
        SUM(t.amount - t.discount_amount)             AS net_revenue,
        SUM(t.amount)                                 AS gross_revenue,
        SUM(t.discount_amount)                        AS total_discounts,
        AVG(t.amount - t.discount_amount)             AS avg_order_value
    FROM transactions t
    WHERE t.status = 'completed'
    GROUP BY DATE_FORMAT(t.transaction_date, '%Y-%m-01'), YEAR(t.transaction_date), MONTH(t.transaction_date)
    ORDER BY month_start ASC
""")

_CHANNEL_QUERY = text("""
    SELECT
        c.acquisition_channel,
        SUM(t.amount - t.discount_amount) AS net_revenue,
        COUNT(DISTINCT t.customer_id)     AS unique_customers,
        COUNT(t.id)                       AS transactions
    FROM transactions t
    INNER JOIN customers c ON c.id = t.customer_id
    WHERE t.status = 'completed'
    GROUP BY c.acquisition_channel
    ORDER BY net_revenue DESC
""")


def run(
    db: Session,
    figures_dir: Path,
    metrics_dir: Path,
) -> EDAResult:
    """Run monthly revenue trend analysis."""
    result = EDAResult(module="revenue")
    logger.info("Running revenue analysis")

    # ── Load data ─────────────────────────────────────────────────────────────
    try:
        monthly_df = pd.read_sql(_MONTHLY_QUERY, db.bind)  # type: ignore[arg-type]
        channel_df = pd.read_sql(_CHANNEL_QUERY, db.bind)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001
        result.error = str(exc)
        logger.error("Revenue query failed: {e}", e=exc)
        return result

    if monthly_df.empty:
        return handle_empty(result, figures_dir / "revenue_monthly_trend",
                            "No completed transactions found for revenue analysis.")

    monthly_df["month_start"] = pd.to_datetime(monthly_df["month_start"])
    monthly_df["net_revenue"]  = monthly_df["net_revenue"].astype(float)
    monthly_df["gross_revenue"] = monthly_df["gross_revenue"].astype(float)
    monthly_df["rolling_3m"]   = monthly_df["net_revenue"].rolling(3, min_periods=1).mean()
    monthly_df["cumulative"]   = monthly_df["net_revenue"].cumsum()
    monthly_df["month_label"]  = monthly_df["month_start"].dt.strftime("%b %Y")

    result.dataframes["monthly_revenue"] = monthly_df

    # ── Metrics ───────────────────────────────────────────────────────────────
    result.metrics["total_net_revenue"]      = round(float(monthly_df["net_revenue"].sum()), 2)
    result.metrics["total_gross_revenue"]    = round(float(monthly_df["gross_revenue"].sum()), 2)
    result.metrics["total_transactions"]     = int(monthly_df["transactions"].sum())
    result.metrics["total_unique_customers"] = int(monthly_df["unique_customers"].sum())
    result.metrics["avg_monthly_revenue"]    = round(float(monthly_df["net_revenue"].mean()), 2)
    result.metrics["best_month"]             = monthly_df.loc[monthly_df["net_revenue"].idxmax(), "month_label"]
    result.metrics["worst_month"]            = monthly_df.loc[monthly_df["net_revenue"].idxmin(), "month_label"]
    result.metrics["months_analysed"]        = len(monthly_df)

    # ── 1. Monthly revenue line with rolling average ──────────────────────────
    fig_trend = FigureFactory.plotly("Monthly Net Revenue with 3-Month Rolling Average")
    fig_trend.add_trace(go.Bar(
        x=monthly_df["month_start"],
        y=monthly_df["net_revenue"],
        name="Monthly Revenue",
        marker_color=BakewellTheme.PALETTE[0],
        opacity=0.7,
    ))
    fig_trend.add_trace(go.Scatter(
        x=monthly_df["month_start"],
        y=monthly_df["rolling_3m"],
        name="3-Month Rolling Avg",
        line=dict(color=BakewellTheme.PALETTE[2], width=2.5, dash="dot"),
        mode="lines",
    ))
    fig_trend.update_layout(
        xaxis_title="Month",
        yaxis_title="Net Revenue (£)",
        legend=dict(orientation="h", y=1.02),
        barmode="group",
    )
    result.figures.extend(save_figure(fig_trend, figures_dir / "revenue_monthly_trend"))

    # ── 2. YoY grouped bar ────────────────────────────────────────────────────
    if monthly_df["year"].nunique() > 1:
        fig_yoy = px.bar(
            monthly_df,
            x="month",
            y="net_revenue",
            color="year",
            barmode="group",
            color_discrete_sequence=BakewellTheme.PALETTE,
            title="Year-on-Year Monthly Revenue",
            labels={"month": "Month", "net_revenue": "Net Revenue (£)", "year": "Year"},
        )
        fig_yoy.update_layout(xaxis=dict(tickmode="linear", dtick=1))
        result.figures.extend(save_figure(fig_yoy, figures_dir / "revenue_yoy"))

    # ── 3. Cumulative revenue area ────────────────────────────────────────────
    fig_cum = px.area(
        monthly_df,
        x="month_start",
        y="cumulative",
        title="Cumulative Net Revenue Over Time",
        labels={"month_start": "Month", "cumulative": "Cumulative Revenue (£)"},
        color_discrete_sequence=[BakewellTheme.PALETTE[0]],
    )
    result.figures.extend(save_figure(fig_cum, figures_dir / "revenue_cumulative"))

    # ── 4. Revenue by acquisition channel (Matplotlib) ────────────────────────
    if not channel_df.empty:
        channel_df["net_revenue"] = channel_df["net_revenue"].astype(float)
        channel_df = channel_df.sort_values("net_revenue", ascending=True)

        fig_ch, ax = FigureFactory.matplotlib("Net Revenue by Acquisition Channel")
        colours = BakewellTheme.PALETTE[: len(channel_df)]
        ax.barh(channel_df["acquisition_channel"], channel_df["net_revenue"], color=colours[::-1])
        format_currency_axis(ax)
        ax.set_xlabel("Net Revenue (£)", fontsize=BakewellTheme.AXIS_LABEL_SIZE)
        ax.set_ylabel("Acquisition Channel", fontsize=BakewellTheme.AXIS_LABEL_SIZE)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        plt.tight_layout()
        result.figures.extend(save_figure(fig_ch, figures_dir / "revenue_by_channel.png"))

    # ── 5. Seaborn box — monthly distribution per year ────────────────────────
    if monthly_df["year"].nunique() > 1:
        fig_box, ax = FigureFactory.matplotlib("Monthly Revenue Distribution by Year")
        sns.boxplot(
            data=monthly_df,
            x="year",
            y="net_revenue",
            palette=BakewellTheme.PALETTE[: monthly_df["year"].nunique()],
            ax=ax,
            linewidth=1.5,
        )
        format_currency_axis(ax)
        ax.set_xlabel("Year", fontsize=BakewellTheme.AXIS_LABEL_SIZE)
        ax.set_ylabel("Monthly Net Revenue (£)", fontsize=BakewellTheme.AXIS_LABEL_SIZE)
        plt.tight_layout()
        result.figures.extend(save_figure(fig_box, figures_dir / "revenue_monthly_box.png"))

    # ── 6. Summary table ──────────────────────────────────────────────────────
    display_cols = ["month_label", "transactions", "unique_customers", "net_revenue", "avg_order_value"]
    tbl_df = monthly_df[display_cols].copy()
    tbl_df["net_revenue"]      = tbl_df["net_revenue"].round(2)
    tbl_df["avg_order_value"]  = tbl_df["avg_order_value"].round(2)
    tbl_fig = build_summary_table(tbl_df.tail(24), title="Monthly Revenue (Last 24 Months)")
    result.figures.extend(save_figure(tbl_fig, figures_dir / "revenue_table"))

    # ── Persist ───────────────────────────────────────────────────────────────
    result.save_metrics_json(metrics_dir / "revenue.json")
    result.save_dataframe_csv("monthly_revenue", metrics_dir / "revenue_monthly.csv")

    logger.success(
        "Revenue analysis complete: £{rev:,.0f} across {m} months",
        rev=result.metrics["total_net_revenue"],
        m=result.metrics["months_analysed"],
    )
    return result
