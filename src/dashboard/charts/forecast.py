"""Forecast Trends + Spend Distribution charts."""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

_PALETTE = ["#636EFA","#EF553B","#00CC96","#AB63FA","#FFA15A","#19D3F3"]


def _empty(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=f"{title} — No data available",
        template="plotly_dark", height=400,
        annotations=[dict(text="No data", x=0.5, y=0.5, showarrow=False,
                          font=dict(size=18, color="grey"), xref="paper", yref="paper")],
    )
    return fig


def forecast_trend(df_pred: pd.DataFrame, df_actual: pd.DataFrame | None = None) -> go.Figure:
    """Forecast line with actual overlay where available."""
    if df_pred.empty or "total_predicted_spend" not in df_pred.columns:
        return _empty("Forecast Trends")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_pred["year_month"], y=df_pred["total_predicted_spend"],
        mode="lines+markers", name="Predicted Total Spend",
        line=dict(color=_PALETTE[0], width=2, dash="solid"),
        marker=dict(size=7),
    ))
    if df_actual is not None and not df_actual.empty and "actual_revenue" in df_actual.columns:
        fig.add_trace(go.Scatter(
            x=df_actual["year_month"], y=df_actual["actual_revenue"],
            mode="lines+markers", name="Actual Revenue",
            line=dict(color=_PALETTE[2], width=2, dash="dot"),
            marker=dict(size=7, symbol="diamond"),
        ))
    fig.update_layout(
        title="Forecast Spend vs Actual Revenue",
        template="plotly_dark", height=450, hovermode="x unified",
        yaxis_title="Amount (£)",
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def forecast_band(df_pred: pd.DataFrame) -> go.Figure:
    """Forecast with min/max band shading."""
    if df_pred.empty or "avg_predicted_spend" not in df_pred.columns:
        return _empty("Forecast Band")

    fig = go.Figure()
    if "max_predicted_spend" in df_pred.columns and "min_predicted_spend" in df_pred.columns:
        x_fill = list(df_pred["year_month"]) + list(df_pred["year_month"])[::-1]
        y_fill = (list(df_pred["max_predicted_spend"]) +
                  list(df_pred["min_predicted_spend"])[::-1])
        fig.add_trace(go.Scatter(
            x=x_fill, y=y_fill,
            fill="toself", fillcolor="rgba(99,110,250,0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Min–Max Range", showlegend=True,
        ))
    fig.add_trace(go.Scatter(
        x=df_pred["year_month"], y=df_pred["avg_predicted_spend"],
        mode="lines+markers", name="Avg Predicted Spend",
        line=dict(color=_PALETTE[0], width=2),
    ))
    fig.update_layout(
        title="Monthly Average Predicted Spend with Range Band",
        template="plotly_dark", height=450, hovermode="x unified",
        yaxis_title="Avg Predicted Spend (£)",
    )
    return fig


def forecast_customer_count(df_pred: pd.DataFrame) -> go.Figure:
    """Bar: number of customers scored per month."""
    if df_pred.empty or "n_customers" not in df_pred.columns:
        return _empty("Forecast Customer Count")

    fig = go.Figure(go.Bar(
        x=df_pred["year_month"], y=df_pred["n_customers"],
        marker_color=_PALETTE[2], name="Customers Scored",
        text=df_pred["n_customers"], textposition="outside",
    ))
    fig.update_layout(
        title="Customers Scored per Forecast Period",
        template="plotly_dark", height=380, yaxis_title="Customers",
    )
    return fig


# ── Spend Distribution ────────────────────────────────────────────────────────

def spend_histogram(df: pd.DataFrame) -> go.Figure:
    """Histogram of annual customer spend."""
    if df.empty or "annual_spend" not in df.columns:
        return _empty("Spend Distribution")

    vals = df["annual_spend"].dropna()
    p99 = float(np.percentile(vals, 99))
    vals_clipped = vals[vals <= p99]

    fig = go.Figure(go.Histogram(
        x=vals_clipped, nbinsx=50,
        marker_color=_PALETTE[0], opacity=0.80,
        name="Annual Spend",
    ))
    fig.update_layout(
        title="Annual Customer Spend Distribution (clipped at p99)",
        template="plotly_dark", height=420,
        xaxis_title="Annual Spend (£)", yaxis_title="Count",
    )
    return fig


def spend_percentile_box(df: pd.DataFrame) -> go.Figure:
    """Box plots for 30d / 90d / 365d spend."""
    cols = {
        "30-day":  "total_spend_30d"  if "total_spend_30d"  in df.columns else None,
        "90-day":  "quarterly_spend"  if "quarterly_spend"  in df.columns else None,
        "Annual":  "annual_spend"     if "annual_spend"     in df.columns else None,
    }
    available = {k: v for k, v in cols.items() if v and v in df.columns}
    if not available:
        return _empty("Spend Percentiles")

    fig = go.Figure()
    for label, col in available.items():
        fig.add_trace(go.Box(
            y=df[col].dropna(),
            name=label,
            boxmean="sd",
        ))
    fig.update_layout(
        title="Customer Spend Distribution by Window",
        template="plotly_dark", height=430, yaxis_title="Spend (£)",
    )
    return fig


def spend_violin(df: pd.DataFrame) -> go.Figure:
    """Violin plot of annual spend."""
    if df.empty or "annual_spend" not in df.columns:
        return _empty("Spend Violin")

    vals = df["annual_spend"].dropna()
    p95  = float(np.percentile(vals, 95))

    fig = go.Figure(go.Violin(
        y=vals[vals <= p95],
        box_visible=True, meanline_visible=True,
        fillcolor=_PALETTE[4], opacity=0.7,
        line_color="white",
        name="Annual Spend",
    ))
    fig.update_layout(
        title="Annual Spend Violin (clipped at p95)",
        template="plotly_dark", height=430, yaxis_title="Annual Spend (£)",
    )
    return fig
