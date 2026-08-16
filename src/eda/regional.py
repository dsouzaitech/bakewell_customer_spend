"""
src.eda.regional
================
Regional customer and revenue analysis by country.

Charts produced
---------------
1. Plotly choropleth — net revenue per country.
2. Plotly horizontal bar — top 20 countries by revenue.
3. Plotly grouped bar — customers vs revenue by country (top 15).
4. Plotly pie — customer count share by country.
5. Seaborn heatmap — revenue by country × acquisition channel.
6. Summary table.

Output files
------------
``reports/figures/eda/regional_choropleth.html``
``reports/figures/eda/regional_revenue_bar.html``
``reports/figures/eda/regional_customers_vs_revenue.html``
``reports/figures/eda/regional_pie.html``
``reports/figures/eda/regional_heatmap.png``
``reports/metrics/eda/regional.json``
``reports/metrics/eda/regional.csv``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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
    save_figure,
)

logger = get_logger(__name__)

_REGIONAL_QUERY = text("""
    SELECT
        COALESCE(c.country_code, 'Unknown')   AS country_code,
        COUNT(DISTINCT c.id)                   AS total_customers,
        COUNT(t.id)                            AS total_transactions,
        SUM(t.amount - t.discount_amount)      AS net_revenue,
        AVG(t.amount - t.discount_amount)      AS avg_order_value,
        SUM(t.amount - t.discount_amount)
            / NULLIF(COUNT(DISTINCT c.id), 0)  AS revenue_per_customer
    FROM customers c
    LEFT JOIN transactions t
           ON  t.customer_id = c.id
           AND t.status = 'completed'
    GROUP BY COALESCE(c.country_code, 'Unknown')
    ORDER BY net_revenue DESC
""")

_CHANNEL_COUNTRY_QUERY = text("""
    SELECT
        COALESCE(c.country_code, 'Unknown') AS country_code,
        c.acquisition_channel,
        SUM(t.amount - t.discount_amount)   AS net_revenue
    FROM customers c
    INNER JOIN transactions t
           ON  t.customer_id = c.id
           AND t.status = 'completed'
    GROUP BY COALESCE(c.country_code, 'Unknown'), c.acquisition_channel
""")


def run(
    db: Session,
    figures_dir: Path,
    metrics_dir: Path,
) -> EDAResult:
    """Run regional analysis."""
    result = EDAResult(module="regional")
    logger.info("Running regional analysis")

    try:
        regional_df = pd.read_sql(_REGIONAL_QUERY, db.bind)  # type: ignore[arg-type]
        channel_country_df = pd.read_sql(_CHANNEL_COUNTRY_QUERY, db.bind)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001
        result.error = str(exc)
        return result

    if regional_df.empty or regional_df["net_revenue"].isna().all():
        return handle_empty(result, figures_dir / "regional_revenue_bar",
                            "No regional data found.")

    regional_df["net_revenue"]          = regional_df["net_revenue"].astype(float).fillna(0)
    regional_df["revenue_per_customer"] = regional_df["revenue_per_customer"].astype(float).fillna(0)
    regional_df["avg_order_value"]      = regional_df["avg_order_value"].astype(float).fillna(0)
    result.dataframes["regional"] = regional_df

    # ── Metrics ───────────────────────────────────────────────────────────────
    top_country = regional_df.iloc[0]["country_code"] if len(regional_df) > 0 else "N/A"
    result.metrics["countries_analysed"] = int(regional_df["country_code"].nunique())
    result.metrics["top_country_by_revenue"] = top_country
    result.metrics["top_country_revenue"] = round(float(regional_df.iloc[0]["net_revenue"]), 2) if len(regional_df) > 0 else 0
    result.metrics["total_net_revenue"] = round(float(regional_df["net_revenue"].sum()), 2)
    result.metrics["countries_without_revenue"] = int((regional_df["net_revenue"] == 0).sum())

    top15 = regional_df.head(15)
    top20 = regional_df.head(20)

    # ── 1. Choropleth ─────────────────────────────────────────────────────────
    known = regional_df[regional_df["country_code"] != "Unknown"]
    if not known.empty:
        fig_choro = px.choropleth(
            known,
            locations="country_code",
            locationmode="ISO-3",
            color="net_revenue",
            hover_name="country_code",
            hover_data=["total_customers", "avg_order_value"],
            color_continuous_scale="Blues",
            title="Net Revenue by Country",
            labels={"net_revenue": "Net Revenue (£)"},
        )
        fig_choro.update_layout(geo=dict(showframe=False, showcoastlines=True))
        result.figures.extend(save_figure(fig_choro, figures_dir / "regional_choropleth"))

    # ── 2. Horizontal bar — top 20 countries by revenue ───────────────────────
    fig_bar = px.bar(
        top20.sort_values("net_revenue"),
        x="net_revenue",
        y="country_code",
        orientation="h",
        color="net_revenue",
        color_continuous_scale="Blues",
        title="Top 20 Countries by Net Revenue",
        text=top20.sort_values("net_revenue")["net_revenue"].apply(lambda v: f"£{v:,.0f}"),
        labels={"net_revenue": "Net Revenue (£)", "country_code": "Country"},
    )
    fig_bar.update_traces(textposition="outside")
    result.figures.extend(save_figure(fig_bar, figures_dir / "regional_revenue_bar"))

    # ── 3. Grouped bar — customers vs revenue ─────────────────────────────────
    fig_group = go.Figure()
    fig_group.add_trace(go.Bar(
        name="Customers",
        x=top15["country_code"],
        y=top15["total_customers"],
        marker_color=BakewellTheme.PALETTE[0],
        yaxis="y",
    ))
    fig_group.add_trace(go.Bar(
        name="Net Revenue (£)",
        x=top15["country_code"],
        y=top15["net_revenue"],
        marker_color=BakewellTheme.PALETTE[2],
        yaxis="y2",
        opacity=0.75,
    ))
    fig_group.update_layout(
        title="Customers vs Revenue by Country (Top 15)",
        barmode="group",
        yaxis=dict(title="Customer Count"),
        yaxis2=dict(title="Net Revenue (£)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.05),
    )
    result.figures.extend(save_figure(fig_group, figures_dir / "regional_customers_vs_revenue"))

    # ── 4. Pie — customer share ───────────────────────────────────────────────
    fig_pie = px.pie(
        top15,
        names="country_code",
        values="total_customers",
        title="Customer Share by Country (Top 15)",
        color_discrete_sequence=BakewellTheme.PALETTE,
        hole=0.35,
    )
    fig_pie.update_traces(textinfo="label+percent", pull=[0.05] + [0] * (len(top15) - 1))
    result.figures.extend(save_figure(fig_pie, figures_dir / "regional_pie"))

    # ── 5. Seaborn heatmap — revenue by country × channel ────────────────────
    if not channel_country_df.empty:
        channel_country_df["net_revenue"] = channel_country_df["net_revenue"].astype(float).fillna(0)
        top_countries = top15["country_code"].tolist()
        pivot = channel_country_df[
            channel_country_df["country_code"].isin(top_countries)
        ].pivot_table(
            index="country_code",
            columns="acquisition_channel",
            values="net_revenue",
            fill_value=0,
        )
        if not pivot.empty:
            fig_heat, ax = FigureFactory.matplotlib(
                "Revenue Heatmap: Country × Acquisition Channel",
                figsize=(12, max(5, len(pivot) * 0.6)),
            )
            sns.heatmap(
                pivot / 1000,
                ax=ax,
                cmap="Blues",
                annot=True,
                fmt=".1f",
                linewidths=0.3,
                cbar_kws={"label": "Net Revenue (£k)"},
            )
            ax.set_xlabel("Acquisition Channel")
            ax.set_ylabel("Country")
            plt.tight_layout()
            result.figures.extend(save_figure(fig_heat, figures_dir / "regional_heatmap.png"))

    # ── 6. Summary table ──────────────────────────────────────────────────────
    display_df = regional_df.head(20).copy()
    for col in ["net_revenue", "avg_order_value", "revenue_per_customer"]:
        display_df[col] = display_df[col].round(2)
    tbl_fig = build_summary_table(display_df, title="Regional Summary (Top 20)", highlight_col="net_revenue")
    result.figures.extend(save_figure(tbl_fig, figures_dir / "regional_table"))

    # ── Persist ───────────────────────────────────────────────────────────────
    result.save_metrics_json(metrics_dir / "regional.json")
    result.save_dataframe_csv("regional", metrics_dir / "regional.csv")

    logger.success(
        "Regional analysis complete: {n} countries, top={top}",
        n=result.metrics["countries_analysed"],
        top=top_country,
    )
    return result
