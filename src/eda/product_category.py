"""
src.eda.product_category
========================
Product and category-level revenue and volume analysis.

Charts produced
---------------
1. Plotly sunburst — revenue by category → subcategory.
2. Plotly bar — top 20 products by revenue.
3. Plotly bar — revenue by product category (stacked by channel).
4. Seaborn bar — average order value by category.
5. Plotly scatter — price vs. transaction volume per product.
6. Summary table — category performance.

Output files
------------
``reports/figures/eda/category_sunburst.html``
``reports/figures/eda/category_top_products.html``
``reports/figures/eda/category_revenue_stacked.html``
``reports/figures/eda/category_aov.png``
``reports/figures/eda/category_price_vs_volume.html``
``reports/metrics/eda/product_category.json``
``reports/metrics/eda/product_category.csv``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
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
    format_currency_axis,
    save_figure,
)

logger = get_logger(__name__)

_CATEGORY_QUERY = text("""
    SELECT
        COALESCE(p.category,    'Uncategorised') AS category,
        COALESCE(p.subcategory, 'Uncategorised') AS subcategory,
        COUNT(DISTINCT t.customer_id)            AS unique_customers,
        COUNT(t.id)                              AS total_transactions,
        SUM(t.quantity)                          AS total_units,
        SUM(t.amount - t.discount_amount)        AS net_revenue,
        AVG(t.amount - t.discount_amount)        AS avg_order_value,
        AVG(p.unit_price)                        AS avg_unit_price
    FROM transactions t
    INNER JOIN products p ON p.id = t.product_id
    WHERE t.status = 'completed'
    GROUP BY COALESCE(p.category, 'Uncategorised'),
             COALESCE(p.subcategory, 'Uncategorised')
    ORDER BY net_revenue DESC
""")

_TOP_PRODUCTS_QUERY = text("""
    SELECT
        p.name                                AS product_name,
        COALESCE(p.category, 'N/A')           AS category,
        p.sku,
        COUNT(t.id)                           AS transactions,
        SUM(t.quantity)                       AS units_sold,
        SUM(t.amount - t.discount_amount)     AS net_revenue,
        AVG(t.amount - t.discount_amount)     AS avg_order_value,
        p.unit_price
    FROM transactions t
    INNER JOIN products p ON p.id = t.product_id
    WHERE t.status = 'completed'
    GROUP BY p.id, p.name, p.category, p.sku, p.unit_price
    ORDER BY net_revenue DESC
    LIMIT 50
""")

_CHANNEL_CATEGORY_QUERY = text("""
    SELECT
        COALESCE(p.category, 'Uncategorised') AS category,
        COALESCE(t.channel, 'Unknown')         AS channel,
        SUM(t.amount - t.discount_amount)      AS net_revenue
    FROM transactions t
    INNER JOIN products p ON p.id = t.product_id
    WHERE t.status = 'completed'
    GROUP BY COALESCE(p.category, 'Uncategorised'),
             COALESCE(t.channel, 'Unknown')
""")


def run(
    db: Session,
    figures_dir: Path,
    metrics_dir: Path,
) -> EDAResult:
    """Run product category analysis."""
    result = EDAResult(module="product_category")
    logger.info("Running product category analysis")

    try:
        cat_df      = pd.read_sql(_CATEGORY_QUERY, db.bind)       # type: ignore[arg-type]
        product_df  = pd.read_sql(_TOP_PRODUCTS_QUERY, db.bind)   # type: ignore[arg-type]
        ch_cat_df   = pd.read_sql(_CHANNEL_CATEGORY_QUERY, db.bind) # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001
        result.error = str(exc)
        return result

    if cat_df.empty:
        return handle_empty(result, figures_dir / "category_sunburst",
                            "No product transaction data found.")

    for df in [cat_df, product_df, ch_cat_df]:
        for col in df.select_dtypes(include="object").columns:
            pass  # keep as str
        for col in ["net_revenue", "avg_order_value", "avg_unit_price", "avg_order_value", "unit_price"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    result.dataframes["categories"] = cat_df
    result.dataframes["products"]   = product_df

    top_cat = cat_df.iloc[0]["category"] if len(cat_df) > 0 else "N/A"
    result.metrics["categories"]          = int(cat_df["category"].nunique())
    result.metrics["subcategories"]        = len(cat_df)
    result.metrics["top_category"]         = top_cat
    result.metrics["top_category_revenue"] = round(float(cat_df.iloc[0]["net_revenue"]), 2) if len(cat_df) > 0 else 0
    result.metrics["total_products"]       = len(product_df)
    result.metrics["total_net_revenue"]    = round(float(cat_df["net_revenue"].sum()), 2)

    # ── 1. Sunburst ───────────────────────────────────────────────────────────
    fig_sun = px.sunburst(
        cat_df,
        path=["category", "subcategory"],
        values="net_revenue",
        color="avg_order_value",
        color_continuous_scale="Blues",
        title="Revenue by Category → Subcategory",
        labels={"net_revenue": "Net Revenue (£)", "avg_order_value": "AOV (£)"},
    )
    result.figures.extend(save_figure(fig_sun, figures_dir / "category_sunburst"))

    # ── 2. Top 20 products bar ─────────────────────────────────────────────────
    if not product_df.empty:
        top20 = product_df.head(20).sort_values("net_revenue")
        fig_prod = px.bar(
            top20,
            x="net_revenue",
            y="product_name",
            orientation="h",
            color="category",
            color_discrete_sequence=BakewellTheme.PALETTE,
            title="Top 20 Products by Net Revenue",
            text=top20["net_revenue"].apply(lambda v: f"£{v:,.0f}"),
            labels={"net_revenue": "Net Revenue (£)", "product_name": "Product"},
        )
        fig_prod.update_traces(textposition="outside")
        fig_prod.update_layout(height=600, showlegend=True)
        result.figures.extend(save_figure(fig_prod, figures_dir / "category_top_products"))

    # ── 3. Stacked bar — category × channel ──────────────────────────────────
    if not ch_cat_df.empty:
        ch_cat_df["net_revenue"] = ch_cat_df["net_revenue"].astype(float).fillna(0)
        fig_stack = px.bar(
            ch_cat_df,
            x="category",
            y="net_revenue",
            color="channel",
            color_discrete_sequence=BakewellTheme.PALETTE,
            title="Revenue by Category (Stacked by Sales Channel)",
            labels={"net_revenue": "Net Revenue (£)", "category": "Category"},
            barmode="stack",
        )
        fig_stack.update_layout(xaxis_tickangle=-30)
        result.figures.extend(save_figure(fig_stack, figures_dir / "category_revenue_stacked"))

    # ── 4. Seaborn — AOV by category ──────────────────────────────────────────
    cat_aov = (
        cat_df.groupby("category")["avg_order_value"]
        .mean()
        .sort_values(ascending=True)
        .reset_index()
    )
    fig_aov, ax = FigureFactory.matplotlib("Average Order Value by Category")
    colours = BakewellTheme.PALETTE[: len(cat_aov)]
    sns.barplot(
        data=cat_aov,
        y="category",
        x="avg_order_value",
        palette=colours,
        ax=ax,
        orient="h",
    )
    format_currency_axis(ax)
    ax.set_xlabel("Avg Order Value (£)", fontsize=BakewellTheme.AXIS_LABEL_SIZE)
    ax.set_ylabel("Category", fontsize=BakewellTheme.AXIS_LABEL_SIZE)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    result.figures.extend(save_figure(fig_aov, figures_dir / "category_aov.png"))

    # ── 5. Scatter — unit price vs. transaction volume ─────────────────────────
    if not product_df.empty:
        fig_scatter = px.scatter(
            product_df,
            x="unit_price",
            y="transactions",
            color="category",
            size="net_revenue",
            size_max=30,
            hover_data=["product_name", "sku", "units_sold"],
            color_discrete_sequence=BakewellTheme.PALETTE,
            title="Unit Price vs. Transaction Volume (size = Revenue)",
            labels={"unit_price": "Unit Price (£)", "transactions": "Transaction Count"},
            opacity=0.75,
        )
        result.figures.extend(save_figure(fig_scatter, figures_dir / "category_price_vs_volume"))

    # ── 6. Summary table ──────────────────────────────────────────────────────
    disp = cat_df.head(20).copy()
    for col in ["net_revenue", "avg_order_value", "avg_unit_price"]:
        if col in disp.columns:
            disp[col] = disp[col].round(2)
    tbl_fig = build_summary_table(disp, title="Category Performance Summary", highlight_col="net_revenue")
    result.figures.extend(save_figure(tbl_fig, figures_dir / "category_table"))

    result.save_metrics_json(metrics_dir / "product_category.json")
    result.save_dataframe_csv("categories", metrics_dir / "product_category.csv")

    logger.success(
        "Product category analysis complete: {cats} categories, top={top}",
        cats=result.metrics["categories"],
        top=top_cat,
    )
    return result
