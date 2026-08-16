"""Regional Analysis charts."""
from __future__ import annotations
import pandas as pd
import plotly.express as px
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


def regional_revenue_bar(df: pd.DataFrame) -> go.Figure:
    """Grouped bars: revenue + order count by region."""
    if df.empty or "region" not in df.columns:
        return _empty("Regional Revenue")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=df["region"], y=df["total_revenue"],
               name="Total Revenue", marker_color=_PALETTE[0]),
        secondary_y=False,
    )
    if "order_count" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["region"], y=df["order_count"],
                       name="Order Count", mode="markers+lines",
                       marker=dict(color=_PALETTE[1], size=10),
                       line=dict(width=2)),
            secondary_y=True,
        )
    fig.update_layout(
        title="Revenue & Orders by Region",
        template="plotly_dark", height=450, hovermode="x unified",
    )
    fig.update_yaxes(title_text="Revenue (£)", secondary_y=False)
    fig.update_yaxes(title_text="Order Count", secondary_y=True)
    return fig


def regional_pie(df: pd.DataFrame) -> go.Figure:
    """Donut chart of revenue share by region."""
    if df.empty or "total_revenue" not in df.columns:
        return _empty("Regional Share")

    fig = go.Figure(go.Pie(
        labels=df["region"], values=df["total_revenue"],
        hole=0.45, textinfo="percent+label",
        marker=dict(colors=_PALETTE * 5),
    ))
    fig.update_layout(
        title="Revenue Share by Region",
        template="plotly_dark", height=420,
    )
    return fig


def regional_aov_bar(df: pd.DataFrame) -> go.Figure:
    """Average order value by region."""
    if df.empty or "avg_order_value" not in df.columns:
        return _empty("AOV by Region")

    df_s = df.sort_values("avg_order_value", ascending=True)
    fig = go.Figure(go.Bar(
        x=df_s["avg_order_value"], y=df_s["region"],
        orientation="h",
        marker=dict(color=df_s["avg_order_value"], colorscale="Teal", showscale=True),
        text=df_s["avg_order_value"].round(2).apply(lambda v: f"£{v:.2f}"),
        textposition="outside",
    ))
    fig.update_layout(
        title="Average Order Value by Region",
        template="plotly_dark", height=400,
        xaxis_title="AOV (£)",
    )
    return fig


def regional_customers_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter: revenue vs unique customers per region, bubble = AOV."""
    if df.empty or "total_revenue" not in df.columns or "unique_customers" not in df.columns:
        return _empty("Revenue vs Customers by Region")

    fig = px.scatter(
        df,
        x="unique_customers", y="total_revenue",
        size="avg_order_value" if "avg_order_value" in df.columns else None,
        color="region",
        text="region",
        template="plotly_dark",
        labels={"unique_customers": "Unique Customers", "total_revenue": "Revenue (£)"},
        title="Revenue vs Customer Count by Region (bubble = AOV)",
        color_discrete_sequence=_PALETTE,
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(height=450)
    return fig
