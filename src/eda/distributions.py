"""
src.eda.distributions
=====================
Distribution plots for key customer spend metrics.

Distributions analysed
-----------------------
- Transaction net amount (histogram + KDE).
- Customer lifetime spend (histogram + KDE).
- Order frequency per customer (histogram).
- Average order value (AOV) per customer (histogram + CDF).
- Days between purchases (inter-purchase interval).
- Discount amount distribution.
- Spend quantile (decile) analysis.

Charts produced
---------------
1. Seaborn FacetGrid — per-channel spend distribution.
2. Plotly histogram — net amount with KDE.
3. Plotly histogram + CDF — customer lifetime spend.
4. Matplotlib subplot grid — frequency, AOV, inter-purchase, discount.
5. Plotly bar — revenue by decile.

Output files
------------
``reports/figures/eda/dist_channel_facet.png``
``reports/figures/eda/dist_net_amount.html``
``reports/figures/eda/dist_customer_spend.html``
``reports/figures/eda/dist_grid.png``
``reports/figures/eda/dist_deciles.html``
``reports/metrics/eda/distributions.json``
``reports/metrics/eda/distributions.csv``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from scipy import stats as scipy_stats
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

_TXN_QUERY = text("""
    SELECT
        t.customer_id,
        t.transaction_date,
        t.amount - t.discount_amount   AS net_amount,
        t.discount_amount,
        t.quantity,
        c.acquisition_channel
    FROM transactions t
    INNER JOIN customers c ON c.id = t.customer_id
    WHERE t.status = 'completed'
    ORDER BY t.customer_id, t.transaction_date
    LIMIT 100000
""")


def run(
    db: Session,
    figures_dir: Path,
    metrics_dir: Path,
) -> EDAResult:
    """Run distribution analysis."""
    result = EDAResult(module="distributions")
    logger.info("Running distribution analysis")

    try:
        df = pd.read_sql(_TXN_QUERY, db.bind)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001
        result.error = str(exc)
        return result

    if df.empty:
        return handle_empty(result, figures_dir / "dist_net_amount",
                            "No completed transactions found.")

    df["net_amount"]        = df["net_amount"].astype(float)
    df["discount_amount"]   = df["discount_amount"].astype(float)
    df["transaction_date"]  = pd.to_datetime(df["transaction_date"])

    # ── Per-customer aggregates ───────────────────────────────────────────────
    cust_agg = (
        df.groupby("customer_id")
        .agg(
            lifetime_spend=("net_amount", "sum"),
            order_count=("net_amount", "count"),
            avg_order_value=("net_amount", "mean"),
        )
        .reset_index()
    )

    # Inter-purchase interval (days between consecutive transactions per customer)
    df_sorted = df.sort_values(["customer_id", "transaction_date"])
    df_sorted["prev_date"] = df_sorted.groupby("customer_id")["transaction_date"].shift(1)
    df_sorted["inter_days"] = (
        df_sorted["transaction_date"] - df_sorted["prev_date"]
    ).dt.days
    inter_df = df_sorted["inter_days"].dropna()

    result.dataframes["customer_agg"] = cust_agg

    # ── Metrics ───────────────────────────────────────────────────────────────
    result.metrics["transactions"]           = len(df)
    result.metrics["customers"]              = len(cust_agg)
    result.metrics["mean_net_amount"]        = round(float(df["net_amount"].mean()), 2)
    result.metrics["median_net_amount"]      = round(float(df["net_amount"].median()), 2)
    result.metrics["std_net_amount"]         = round(float(df["net_amount"].std()), 2)
    result.metrics["skewness_net_amount"]    = round(float(df["net_amount"].skew()), 4)
    result.metrics["kurtosis_net_amount"]    = round(float(df["net_amount"].kurtosis()), 4)
    result.metrics["mean_lifetime_spend"]    = round(float(cust_agg["lifetime_spend"].mean()), 2)
    result.metrics["median_lifetime_spend"]  = round(float(cust_agg["lifetime_spend"].median()), 2)
    result.metrics["mean_order_frequency"]   = round(float(cust_agg["order_count"].mean()), 2)
    result.metrics["mean_aov"]               = round(float(cust_agg["avg_order_value"].mean()), 2)
    result.metrics["mean_inter_purchase_days"] = round(float(inter_df.mean()), 1) if not inter_df.empty else None
    result.metrics["percentiles_net_amount"] = {
        str(p): round(float(df["net_amount"].quantile(p / 100)), 2)
        for p in [10, 25, 50, 75, 90, 95, 99]
    }

    # ── 1. Seaborn FacetGrid — spend per channel ──────────────────────────────
    top_channels = df["acquisition_channel"].value_counts().index[:4].tolist()
    df_ch = df[df["acquisition_channel"].isin(top_channels) & (df["net_amount"] > 0)].copy()
    df_ch["log_amount"] = np.log1p(df_ch["net_amount"])

    if not df_ch.empty:
        g = sns.FacetGrid(
            df_ch,
            col="acquisition_channel",
            col_wrap=2,
            height=4,
            aspect=1.4,
            palette=BakewellTheme.PALETTE,
        )
        g.map_dataframe(sns.histplot, x="log_amount", kde=True, bins=30,
                        color=BakewellTheme.PALETTE[0], alpha=0.7)
        g.set_titles(col_template="{col_name}")
        g.set_axis_labels("log(1 + Net Amount)", "Count")
        g.figure.suptitle("Spend Distribution by Acquisition Channel (log scale)", y=1.02,
                           fontsize=BakewellTheme.TITLE_SIZE)
        plt.tight_layout()
        result.figures.extend(save_figure(g.figure, figures_dir / "dist_channel_facet.png"))

    # ── 2. Plotly net amount histogram ────────────────────────────────────────
    # Cap at 99th percentile for readability
    cap = float(df["net_amount"].quantile(0.99))
    df_plot = df[df["net_amount"].between(0.01, cap)]

    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(
        x=df_plot["net_amount"],
        nbinsx=60,
        name="Net Amount",
        marker_color=BakewellTheme.PALETTE[0],
        opacity=0.75,
        histnorm="",
    ))
    # KDE overlay via density estimation
    try:
        kde = scipy_stats.gaussian_kde(df_plot["net_amount"].dropna())
        x_range = np.linspace(df_plot["net_amount"].min(), df_plot["net_amount"].max(), 300)
        kde_y    = kde(x_range) * len(df_plot) * (cap / 60)
        fig_hist.add_trace(go.Scatter(
            x=x_range, y=kde_y,
            mode="lines",
            line=dict(color=BakewellTheme.PALETTE[2], width=2.5),
            name="KDE",
        ))
    except Exception:  # noqa: BLE001
        pass

    fig_hist.update_layout(
        title="Transaction Net Amount Distribution",
        xaxis_title="Net Amount (£)",
        yaxis_title="Count",
        legend=dict(orientation="h"),
        barmode="overlay",
    )
    result.figures.extend(save_figure(fig_hist, figures_dir / "dist_net_amount"))

    # ── 3. Customer lifetime spend histogram + CDF ────────────────────────────
    lt_cap = float(cust_agg["lifetime_spend"].quantile(0.99))
    lt_plot = cust_agg[cust_agg["lifetime_spend"] <= lt_cap]["lifetime_spend"].sort_values()

    fig_cdf = go.Figure()
    fig_cdf.add_trace(go.Histogram(
        x=lt_plot,
        nbinsx=50,
        name="Lifetime Spend",
        marker_color=BakewellTheme.PALETTE[0],
        opacity=0.7,
        yaxis="y",
    ))
    # CDF
    cdf_y = np.arange(1, len(lt_plot) + 1) / len(lt_plot)
    fig_cdf.add_trace(go.Scatter(
        x=lt_plot.values,
        y=cdf_y * lt_plot.max() * 0.8,  # scale to overlay on histogram
        mode="lines",
        name="CDF (scaled)",
        line=dict(color=BakewellTheme.PALETTE[2], width=2, dash="dot"),
    ))
    fig_cdf.update_layout(
        title="Customer Lifetime Spend Distribution (with CDF overlay)",
        xaxis_title="Lifetime Net Spend (£)",
        yaxis_title="Count",
        legend=dict(orientation="h"),
    )
    result.figures.extend(save_figure(fig_cdf, figures_dir / "dist_customer_spend"))

    # ── 4. Matplotlib 2×2 grid ────────────────────────────────────────────────
    fig_grid, axes = FigureFactory.matplotlib(
        "Key Metric Distributions",
        figsize=(16, 10),
        nrows=2,
        ncols=2,
    )
    ax_freq, ax_aov, ax_inter, ax_disc = axes.flat

    # Frequency
    sns.histplot(cust_agg["order_count"], bins=30, kde=True,
                 ax=ax_freq, color=BakewellTheme.PALETTE[0], alpha=0.75)
    ax_freq.set_title("Order Frequency per Customer")
    ax_freq.set_xlabel("Number of Orders")

    # AOV
    aov_cap = float(cust_agg["avg_order_value"].quantile(0.99))
    sns.histplot(
        cust_agg[cust_agg["avg_order_value"] <= aov_cap]["avg_order_value"],
        bins=40, kde=True,
        ax=ax_aov, color=BakewellTheme.PALETTE[1], alpha=0.75,
    )
    ax_aov.set_title("Average Order Value per Customer")
    ax_aov.set_xlabel("AOV (£)")

    # Inter-purchase
    if not inter_df.empty:
        inter_cap = float(inter_df.quantile(0.99))
        sns.histplot(
            inter_df[inter_df <= inter_cap],
            bins=40, kde=True,
            ax=ax_inter, color=BakewellTheme.PALETTE[2], alpha=0.75,
        )
        ax_inter.set_title("Inter-Purchase Interval")
        ax_inter.set_xlabel("Days Between Purchases")

    # Discount
    disc = df[df["discount_amount"] > 0]["discount_amount"]
    if not disc.empty:
        sns.histplot(disc, bins=30, kde=True,
                     ax=ax_disc, color=BakewellTheme.PALETTE[3], alpha=0.75)
        ax_disc.set_title("Discount Amount Distribution (non-zero)")
        ax_disc.set_xlabel("Discount Amount (£)")

    plt.tight_layout()
    result.figures.extend(save_figure(fig_grid, figures_dir / "dist_grid.png"))

    # ── 5. Decile revenue bar ─────────────────────────────────────────────────
    cust_agg["decile"] = pd.qcut(cust_agg["lifetime_spend"], q=10,
                                  labels=[f"D{i}" for i in range(1, 11)],
                                  duplicates="drop")
    decile_rev = (
        cust_agg.groupby("decile", observed=False)["lifetime_spend"]
        .sum()
        .reset_index()
    )
    decile_rev.columns = pd.Index(["decile", "total_spend"])
    decile_rev["pct"] = (decile_rev["total_spend"] / decile_rev["total_spend"].sum() * 100).round(1)

    import plotly.express as px
    fig_dec = px.bar(
        decile_rev,
        x="decile",
        y="total_spend",
        color="total_spend",
        color_continuous_scale="Blues",
        text=decile_rev["pct"].apply(lambda p: f"{p:.1f}%"),
        title="Revenue by Customer Spend Decile (D1=lowest, D10=highest)",
        labels={"decile": "Spend Decile", "total_spend": "Total Net Spend (£)"},
    )
    fig_dec.update_traces(textposition="outside")
    result.figures.extend(save_figure(fig_dec, figures_dir / "dist_deciles"))

    # ── Persist ───────────────────────────────────────────────────────────────
    result.save_metrics_json(metrics_dir / "distributions.json")
    result.save_dataframe_csv("customer_agg", metrics_dir / "distributions.csv")

    logger.success(
        "Distribution analysis complete: {n} txns, {c} customers",
        n=result.metrics["transactions"],
        c=result.metrics["customers"],
    )
    return result
