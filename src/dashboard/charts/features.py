"""Feature Importance charts (from MySQL model_evaluations + customer_features stats)."""
from __future__ import annotations
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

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


def feature_importance_bar(df_stats: pd.DataFrame) -> go.Figure:
    """
    Horizontal bar chart of feature importance.

    ``df_stats`` may be:
        1. A single-row DataFrame of average-abs feature values (from business.py).
        2. A DataFrame with columns ['feature', 'importance'] from SHAP artefacts.
    """
    if df_stats.empty:
        return _empty("Feature Importance")

    # Detect shape
    if "feature" in df_stats.columns and "importance" in df_stats.columns:
        df_fi = df_stats[["feature","importance"]].dropna()
    else:
        # single-row: melt column names into feature names
        df_fi = df_stats.iloc[0].reset_index()
        df_fi.columns = ["feature", "importance"]

    df_fi = df_fi.sort_values("importance", ascending=True)

    fig = go.Figure(go.Bar(
        x=df_fi["importance"], y=df_fi["feature"],
        orientation="h",
        marker=dict(color=df_fi["importance"], colorscale="Plasma", showscale=True,
                    colorbar=dict(title="Importance")),
        text=df_fi["importance"].round(3),
        textposition="outside",
    ))
    fig.update_layout(
        title="Feature Importance (average absolute magnitude)",
        template="plotly_dark", height=max(380, len(df_fi) * 32),
        xaxis_title="Importance",
        margin=dict(l=180),
    )
    return fig


def model_metrics_comparison(df_eval: pd.DataFrame) -> go.Figure:
    """Grouped bar: RMSE / MAE / R² per model (test split)."""
    if df_eval.empty:
        return _empty("Model Metrics Comparison")

    df_test = df_eval[df_eval.get("split", pd.Series(["test"] * len(df_eval))) == "test"] \
              if "split" in df_eval.columns else df_eval

    if df_test.empty:
        df_test = df_eval

    algo_col = "algorithm" if "algorithm" in df_test.columns else "model_name"
    if algo_col not in df_test.columns:
        return _empty("Model Metrics Comparison")

    metrics = [c for c in ["rmse","mae","r2","mape"] if c in df_test.columns]
    if not metrics:
        return _empty("Model Metrics Comparison")

    fig = go.Figure()
    for m in metrics:
        fig.add_trace(go.Bar(
            name=m.upper(), x=df_test[algo_col], y=df_test[m],
        ))
    fig.update_layout(
        title="Model Metrics Comparison (test split)",
        template="plotly_dark", height=450, barmode="group",
        yaxis_title="Metric Value",
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def model_training_history(df_train: pd.DataFrame) -> go.Figure:
    """Scatter timeline of training runs coloured by algorithm."""
    if df_train.empty:
        return _empty("Training History")

    date_col = next((c for c in ["created_at","start_time"] if c in df_train.columns), None)
    metric_col = next((c for c in ["rmse_test","rmse","cv_rmse"] if c in df_train.columns), None)
    algo_col   = next((c for c in ["algorithm","model_name"]    if c in df_train.columns), None)

    if not (date_col and metric_col):
        return _empty("Training History")

    df_train = df_train.dropna(subset=[date_col, metric_col])
    fig = px.scatter(
        df_train, x=date_col, y=metric_col,
        color=algo_col if algo_col else None,
        template="plotly_dark",
        labels={date_col: "Date", metric_col: "RMSE (test)", algo_col: "Algorithm"}
               if algo_col else {date_col: "Date", metric_col: "RMSE (test)"},
        title="Training Run History — RMSE over Time",
        color_discrete_sequence=_PALETTE,
        opacity=0.8,
    )
    fig.update_traces(marker=dict(size=9))
    fig.update_layout(height=430, hovermode="closest")
    return fig
