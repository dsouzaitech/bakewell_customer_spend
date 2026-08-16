"""Product Categories charts."""
from __future__ import annotations
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

_PALETTE = ["#636EFA","#EF553B","#00CC96","#AB63FA","#FFA15A","#19D3F3","#FF6692","#B6E880"]


def _empty(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=f"{title} — No data available",
        template="plotly_dark", height=400,
        annotations=[dict(text="No data", x=0.5, y=0.5, showarrow=False,
                          font=dict(size=18, color="grey"), xref="paper", yref="paper")],
    )
    return fig


def category_revenue_bar(df: pd.DataFrame) -> go.Figure:
    """Horizontal bars: revenue per category."""
    if df.empty or "category" not in df.columns:
        return _empty("Category Revenue")

    df_s = df.sort_values("total_revenue")
    fig = go.Figure(go.Bar(
        x=df_s["total_revenue"], y=df_s["category"],
        orientation="h",
        marker=dict(color=df_s["total_revenue"], colorscale="Viridis", showscale=True),
        text=df_s["total_revenue"].round(0).astype(int).apply(lambda v: f"£{v:,}"),
        textposition="outside",
    ))
    fig.update_layout(
        title="Revenue by Product Category",
        template="plotly_dark", height=max(380, len(df) * 35),
        xaxis_title="Revenue (£)",
        margin=dict(l=130),
    )
    return fig


def category_pie(df: pd.DataFrame) -> go.Figure:
    """Treemap of category revenue share."""
    if df.empty or "category" not in df.columns:
        return _empty("Category Share")

    fig = px.treemap(
        df, path=["category"], values="total_revenue",
        color="total_revenue", color_continuous_scale="Plasma",
        title="Category Revenue Share (Treemap)",
        template="plotly_dark",
    )
    fig.update_layout(height=480)
    return fig


def category_trend_lines(df_trend: pd.DataFrame) -> go.Figure:
    """Line chart: monthly revenue per category."""
    if df_trend.empty or "category" not in df_trend.columns:
        return _empty("Category Trend")

    fig = px.line(
        df_trend, x="year_month", y="revenue", color="category",
        markers=True, template="plotly_dark",
        color_discrete_sequence=_PALETTE,
        labels={"year_month": "Month", "revenue": "Revenue (£)", "category": "Category"},
        title="Monthly Revenue by Category",
    )
    fig.update_layout(height=450, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2))
    return fig


def category_aov_bubble(df: pd.DataFrame) -> go.Figure:
    """Bubble: revenue vs order_count, bubble = AOV."""
    if df.empty or "total_revenue" not in df.columns:
        return _empty("Category AOV Bubble")

    fig = px.scatter(
        df, x="order_count", y="total_revenue",
        size="avg_order_value" if "avg_order_value" in df.columns else None,
        color="category", text="category",
        template="plotly_dark",
        color_discrete_sequence=_PALETTE,
        title="Category: Revenue vs Volume (bubble = AOV)",
        labels={"order_count": "Orders", "total_revenue": "Revenue (£)"},
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(height=480, showlegend=False)
    return fig
