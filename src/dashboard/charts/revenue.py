"""Monthly Revenue charts."""
from __future__ import annotations
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

_PALETTE = ["#636EFA","#EF553B","#00CC96","#AB63FA","#FFA15A","#19D3F3"]


def _empty(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=f"{title} — No data available",
        template="plotly_dark",
        height=400,
        annotations=[dict(text="No data", x=0.5, y=0.5, showarrow=False,
                          font=dict(size=18, color="grey"), xref="paper", yref="paper")],
    )
    return fig


def revenue_over_time(df: pd.DataFrame) -> go.Figure:
    """Bar + line combo: monthly revenue bars + cumulative revenue line."""
    if df.empty or "total_revenue" not in df.columns:
        return _empty("Monthly Revenue")

    df = df.copy()
    df["cumulative_revenue"] = df["total_revenue"].cumsum()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=df["year_month"], y=df["total_revenue"],
               name="Monthly Revenue", marker_color=_PALETTE[0], opacity=0.85),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df["year_month"], y=df["cumulative_revenue"],
                   name="Cumulative Revenue", mode="lines+markers",
                   line=dict(color=_PALETTE[1], width=2)),
        secondary_y=True,
    )
    fig.update_layout(
        title="Monthly Revenue & Cumulative Growth",
        template="plotly_dark", height=450, hovermode="x unified",
        legend=dict(orientation="h", y=-0.15),
        bargap=0.2,
    )
    fig.update_yaxes(title_text="Revenue (£)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative Revenue (£)", secondary_y=True)
    return fig


def revenue_aov_trend(df: pd.DataFrame) -> go.Figure:
    """Average order value + order count over time."""
    if df.empty or "avg_order_value" not in df.columns:
        return _empty("AOV Trend")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=df["year_month"], y=df["avg_order_value"],
                   name="Avg Order Value", mode="lines+markers",
                   line=dict(color=_PALETTE[2], width=2)),
        secondary_y=False,
    )
    if "order_count" in df.columns:
        fig.add_trace(
            go.Bar(x=df["year_month"], y=df["order_count"],
                   name="Order Count", marker_color=_PALETTE[3], opacity=0.6),
            secondary_y=True,
        )
    fig.update_layout(
        title="Average Order Value & Order Volume",
        template="plotly_dark", height=400, hovermode="x unified",
        legend=dict(orientation="h", y=-0.15),
    )
    fig.update_yaxes(title_text="AOV (£)", secondary_y=False)
    fig.update_yaxes(title_text="Order Count", secondary_y=True)
    return fig


def revenue_mom_growth(df: pd.DataFrame) -> go.Figure:
    """Month-over-month revenue growth %."""
    if df.empty or "total_revenue" not in df.columns:
        return _empty("MoM Revenue Growth")

    df = df.copy()
    df["mom_growth_pct"] = df["total_revenue"].pct_change() * 100
    colors = [_PALETTE[0] if v >= 0 else _PALETTE[1]
              for v in df["mom_growth_pct"].fillna(0)]

    fig = go.Figure(go.Bar(
        x=df["year_month"], y=df["mom_growth_pct"],
        marker_color=colors, name="MoM Growth %",
        text=df["mom_growth_pct"].round(1).astype(str) + "%",
        textposition="outside",
    ))
    fig.update_layout(
        title="Month-over-Month Revenue Growth (%)",
        template="plotly_dark", height=400, hovermode="x unified",
        yaxis_title="Growth (%)",
    )
    return fig
