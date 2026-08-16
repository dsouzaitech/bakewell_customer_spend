"""Customer Spend, Top Customers, Segmentation charts."""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

_PALETTE = ["#636EFA","#EF553B","#00CC96","#AB63FA","#FFA15A","#19D3F3","#FF6692"]
_SEGMENT_COLORS = {
    "Champions":           "#00CC96",
    "Loyal Customers":     "#636EFA",
    "Recent Customers":    "#AB63FA",
    "Potential Loyalists": "#FFA15A",
    "At Risk":             "#EF553B",
    "Lost Customers":      "#636a6f",
}


def _empty(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=f"{title} — No data available",
        template="plotly_dark", height=400,
        annotations=[dict(text="No data", x=0.5, y=0.5, showarrow=False,
                          font=dict(size=18, color="grey"), xref="paper", yref="paper")],
    )
    return fig


# ── Top Customers ─────────────────────────────────────────────────────────────

def top_customers_bar(df: pd.DataFrame, n: int = 20) -> go.Figure:
    """Horizontal bar chart of top-N customers by annual spend."""
    if df.empty or "total_spend_365d" not in df.columns:
        return _empty("Top Customers")

    df = df.head(n).sort_values("total_spend_365d")
    label_col = "customer_name" if "customer_name" in df.columns else "customer_id"

    fig = go.Figure(go.Bar(
        x=df["total_spend_365d"], y=df[label_col].astype(str),
        orientation="h",
        marker=dict(color=df["total_spend_365d"], colorscale="Plasma",
                    showscale=True, colorbar=dict(title="Spend £")),
        text=df["total_spend_365d"].round(0).astype(int).apply(lambda v: f"£{v:,}"),
        textposition="outside",
    ))
    fig.update_layout(
        title=f"Top {n} Customers by Annual Spend",
        template="plotly_dark", height=max(400, n * 28),
        xaxis_title="Annual Spend (£)", yaxis_title="",
        margin=dict(l=120),
    )
    return fig


def customer_spend_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter: recency vs spend, bubble = frequency."""
    if df.empty or "recency_days" not in df.columns:
        return _empty("Spend vs Recency")

    fig = px.scatter(
        df.head(2000),
        x="recency_days",
        y="total_spend_365d",
        size="frequency_365d" if "frequency_365d" in df.columns else None,
        color="spend_percentile" if "spend_percentile" in df.columns else None,
        color_continuous_scale="Viridis",
        template="plotly_dark",
        labels={"recency_days": "Recency (days)", "total_spend_365d": "Annual Spend (£)",
                "spend_percentile": "Spend Percentile"},
        title="Customer Spend vs Recency (bubble = purchase frequency)",
        opacity=0.65,
    )
    fig.update_layout(height=500)
    return fig


def rfm_3d_scatter(df: pd.DataFrame) -> go.Figure:
    """3-D RFM scatter coloured by segment."""
    if df.empty or "rfm_recency_score" not in df.columns:
        return _empty("RFM 3D")

    seg_col = "segment" if "segment" in df.columns else None
    colors = (df[seg_col].map(_SEGMENT_COLORS).fillna("#888888")
              if seg_col else _PALETTE[0])

    fig = go.Figure(go.Scatter3d(
        x=df["rfm_recency_score"],
        y=df["rfm_frequency_score"],
        z=df["rfm_monetary_score"],
        mode="markers",
        marker=dict(size=4, color=colors, opacity=0.7),
        text=df.get(seg_col, pd.Series(dtype=str)),
        hovertemplate="R=%{x} F=%{y} M=%{z}<br>%{text}<extra></extra>",
    ))
    fig.update_layout(
        title="RFM 3-D Scatter",
        template="plotly_dark", height=550,
        scene=dict(
            xaxis_title="Recency Score",
            yaxis_title="Frequency Score",
            zaxis_title="Monetary Score",
        ),
    )
    return fig


# ── Segmentation ─────────────────────────────────────────────────────────────

def segment_distribution(df: pd.DataFrame) -> go.Figure:
    """Pie + bar breakdown of customer segments."""
    if df.empty or "segment" not in df.columns:
        return _empty("Customer Segmentation")

    counts = df["segment"].value_counts().reset_index()
    counts.columns = ["segment", "count"]
    colors = [_SEGMENT_COLORS.get(s, "#888") for s in counts["segment"]]

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "pie"}, {"type": "bar"}]],
        subplot_titles=["Segment Share", "Customer Count per Segment"],
    )
    fig.add_trace(
        go.Pie(labels=counts["segment"], values=counts["count"],
               marker_colors=colors, hole=0.4,
               textinfo="percent+label", showlegend=False),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(x=counts["segment"], y=counts["count"],
               marker_color=colors, showlegend=False,
               text=counts["count"], textposition="outside"),
        row=1, col=2,
    )
    fig.update_layout(
        title="Customer Segmentation (RFM)",
        template="plotly_dark", height=450,
    )
    return fig


def segment_spend_box(df: pd.DataFrame) -> go.Figure:
    """Box plot of annual spend per segment."""
    if df.empty or "segment" not in df.columns or "total_spend_365d" not in df.columns:
        return _empty("Spend by Segment")

    segments = df["segment"].unique()
    fig = go.Figure()
    for seg in segments:
        vals = df.loc[df["segment"] == seg, "total_spend_365d"].dropna()
        fig.add_trace(go.Box(
            y=vals, name=seg,
            marker_color=_SEGMENT_COLORS.get(seg, "#888"),
            boxmean="sd",
        ))
    fig.update_layout(
        title="Annual Spend Distribution by Segment",
        template="plotly_dark", height=450,
        yaxis_title="Annual Spend (£)",
    )
    return fig
