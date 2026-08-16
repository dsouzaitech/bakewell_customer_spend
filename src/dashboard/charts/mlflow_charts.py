"""MLflow-specific dashboard charts."""
from __future__ import annotations
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

_PALETTE = ["#636EFA","#EF553B","#00CC96","#AB63FA","#FFA15A","#19D3F3","#FF6692"]


def _empty(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=f"{title} — No data available",
        template="plotly_dark", height=400,
        annotations=[dict(text="No data", x=0.5, y=0.5, showarrow=False,
                          font=dict(size=18, color="grey"), xref="paper", yref="paper")],
    )
    return fig


# ── Experiments ───────────────────────────────────────────────────────────────

def experiments_table(df: pd.DataFrame) -> go.Figure:
    """Table of all MLflow experiments."""
    if df.empty:
        return _empty("MLflow Experiments")

    show_cols = [c for c in ["experiment_id","name","lifecycle_stage"] if c in df.columns]
    fig = go.Figure(go.Table(
        header=dict(
            values=[c.replace("_"," ").title() for c in show_cols],
            fill_color="#2a2a3e", font=dict(color="white", size=13),
            align="left",
        ),
        cells=dict(
            values=[df[c].tolist() for c in show_cols],
            fill_color=[["#1a1a2e","#16213e"] * (len(df)//2 + 1)][:len(df)],
            font=dict(color="white", size=12),
            align="left",
        ),
    ))
    fig.update_layout(
        title="MLflow Experiments",
        template="plotly_dark", height=max(300, len(df) * 38 + 60),
        margin=dict(t=60, b=20),
    )
    return fig


# ── Training History ──────────────────────────────────────────────────────────

def training_history_timeline(df: pd.DataFrame) -> go.Figure:
    """Gantt-style scatter of training runs with RMSE on Y axis."""
    if df.empty:
        return _empty("Training History")

    date_col   = next((c for c in ["start_time","created_at"] if c in df.columns), None)
    metric_col = next((c for c in ["rmse_test","cv_rmse"]     if c in df.columns), None)
    algo_col   = next((c for c in ["algorithm","run_name"]    if c in df.columns), None)

    if not date_col or not metric_col:
        return _empty("Training History")

    df_clean = df.dropna(subset=[date_col, metric_col])
    fig = px.scatter(
        df_clean, x=date_col, y=metric_col, color=algo_col,
        hover_data=["run_id"] if "run_id" in df.columns else None,
        template="plotly_dark",
        color_discrete_sequence=_PALETTE,
        title="Training History — RMSE per Run",
        labels={date_col: "Run Date", metric_col: "RMSE", algo_col or "": "Algorithm"},
    )
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white")))
    fig.update_layout(height=450, hovermode="closest")
    return fig


def training_metrics_table(df: pd.DataFrame) -> go.Figure:
    """Table of best runs sorted by RMSE."""
    if df.empty:
        return _empty("Training Metrics")

    metric_col = next((c for c in ["rmse_test","cv_rmse"] if c in df.columns), None)
    if metric_col:
        df = df.sort_values(metric_col).head(20)

    show_cols = [c for c in ["run_name","algorithm","rmse_test","mae_test","r2_test",
                              "n_estimators","duration_s"] if c in df.columns]
    if not show_cols:
        show_cols = list(df.columns[:6])

    fig = go.Figure(go.Table(
        header=dict(
            values=[c.replace("_"," ").title() for c in show_cols],
            fill_color="#2a2a3e", font=dict(color="white", size=12), align="left",
        ),
        cells=dict(
            values=[df[c].round(4).tolist() if df[c].dtype.kind == "f"
                    else df[c].tolist() for c in show_cols],
            fill_color=[["#1a1a2e","#16213e"] * (len(df)//2 + 1)][:len(df)],
            font=dict(color="white", size=11), align="left",
        ),
    ))
    fig.update_layout(
        title="Top Training Runs (sorted by RMSE)",
        template="plotly_dark", height=max(350, len(df) * 32 + 80),
    )
    return fig


# ── Registered Models ─────────────────────────────────────────────────────────

def registered_models_table(df: pd.DataFrame) -> go.Figure:
    """Table of all registered model versions."""
    if df.empty:
        return _empty("Registered Models")

    show_cols = [c for c in ["model_name","version","stage","status","created_at"]
                 if c in df.columns]
    fig = go.Figure(go.Table(
        header=dict(
            values=[c.replace("_"," ").title() for c in show_cols],
            fill_color="#2a2a3e", font=dict(color="white", size=12), align="left",
        ),
        cells=dict(
            values=[df[c].astype(str).tolist() for c in show_cols],
            fill_color=[["#1a1a2e","#16213e"] * (len(df)//2 + 1)][:len(df)],
            font=dict(color=["white" if s != "Production" else "#00CC96"
                             for s in df.get("stage", ["white"] * len(df))],
                      size=12),
            align="left",
        ),
    ))
    fig.update_layout(
        title="Registered Model Versions",
        template="plotly_dark", height=max(300, len(df) * 36 + 80),
    )
    return fig


def model_versions_timeline(df: pd.DataFrame) -> go.Figure:
    """Scatter: model versions over time coloured by stage."""
    if df.empty or "version" not in df.columns:
        return _empty("Model Versions Timeline")

    stage_colors = {"Production": "#00CC96", "Staging": "#FFA15A",
                    "Archived": "#636a6f", "None": "#636EFA"}
    df["color"] = df.get("stage", pd.Series(["None"] * len(df))).map(stage_colors).fillna("#888")
    date_col = next((c for c in ["created_at","creation_timestamp"] if c in df.columns), None)

    if not date_col:
        return _empty("Model Versions Timeline")

    fig = go.Figure(go.Scatter(
        x=df[date_col], y=df["version"].astype(str),
        mode="markers+text",
        marker=dict(color=df["color"], size=14,
                    line=dict(width=1, color="white")),
        text=df.get("stage", pd.Series([""] * len(df))),
        textposition="top center",
    ))
    fig.update_layout(
        title="Model Version History",
        template="plotly_dark", height=420,
        yaxis_title="Version", xaxis_title="Registration Date",
    )
    return fig


# ── Model Comparison ─────────────────────────────────────────────────────────

def model_comparison_radar(df: pd.DataFrame) -> go.Figure:
    """Radar chart comparing models on RMSE / MAE / R2."""
    if df.empty or "algorithm" not in df.columns:
        return _empty("Model Comparison Radar")

    metrics = [c for c in ["rmse","mae","r2"] if c in df.columns]
    if not metrics:
        return _empty("Model Comparison Radar")

    # Normalise each metric 0-1 per column (lower RMSE/MAE = better → invert)
    df_norm = df[["algorithm"] + metrics].copy().dropna()
    for m in metrics:
        col = df_norm[m]
        rng = col.max() - col.min()
        if rng == 0:
            df_norm[m] = 1.0
        elif m in {"rmse","mae","mape"}:
            df_norm[m] = 1 - (col - col.min()) / rng   # invert: lower is better
        else:
            df_norm[m] = (col - col.min()) / rng

    fig = go.Figure()
    for i, row in df_norm.iterrows():
        vals = [row[m] for m in metrics] + [row[metrics[0]]]  # close the polygon
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=metrics + [metrics[0]],
            fill="toself", name=str(row["algorithm"]),
            line=dict(color=_PALETTE[int(i) % len(_PALETTE)]),
            opacity=0.7,
        ))
    fig.update_layout(
        title="Model Comparison Radar (normalised metrics)",
        template="plotly_dark", height=480,
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        legend=dict(orientation="h", y=-0.1),
    )
    return fig


def model_comparison_bar(df: pd.DataFrame) -> go.Figure:
    """Grouped bar comparing raw RMSE / MAE / R2 across algorithms."""
    if df.empty or "algorithm" not in df.columns:
        return _empty("Model Comparison")

    metrics = [c for c in ["rmse","mae","r2"] if c in df.columns]
    if not metrics:
        return _empty("Model Comparison")

    # Deduplicate: one row per algorithm (best RMSE)
    sort_col = "rmse" if "rmse" in df.columns else metrics[0]
    df_best = df.sort_values(sort_col).drop_duplicates("algorithm", keep="first")

    fig = go.Figure()
    for j, m in enumerate(metrics):
        fig.add_trace(go.Bar(
            name=m.upper(), x=df_best["algorithm"], y=df_best[m],
            marker_color=_PALETTE[j],
            text=df_best[m].round(4), textposition="outside",
        ))
    fig.update_layout(
        title="Model Comparison — Raw Metrics",
        template="plotly_dark", height=450, barmode="group",
        yaxis_title="Metric Value",
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


# ── Best Model ────────────────────────────────────────────────────────────────

def best_model_card(best: dict) -> go.Figure:
    """Single indicator showing the best model's key metrics."""
    if not best:
        return _empty("Best Model")

    algo    = str(best.get("algorithm", "N/A"))
    rmse    = best.get("rmse",  best.get("rmse_test",  "N/A"))
    mae     = best.get("mae",   best.get("mae_test",   "N/A"))
    r2      = best.get("r2",    best.get("r2_test",    "N/A"))

    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    fig = go.Figure()
    fig.add_trace(go.Indicator(
        mode="number+delta",
        value=float(rmse) if isinstance(rmse, (int, float)) else 0,
        title=dict(text=f"Best Model: <b>{algo}</b><br><sub>RMSE (test)</sub>",
                   font=dict(size=20)),
        number=dict(valueformat=".4f", font=dict(size=48, color="#00CC96")),
        domain=dict(x=[0, 0.33], y=[0, 1]),
    ))
    fig.add_trace(go.Indicator(
        mode="number",
        value=float(mae) if isinstance(mae, (int, float)) else 0,
        title=dict(text="MAE (test)", font=dict(size=16)),
        number=dict(valueformat=".4f", font=dict(size=40)),
        domain=dict(x=[0.33, 0.67], y=[0, 1]),
    ))
    fig.add_trace(go.Indicator(
        mode="number",
        value=float(r2) if isinstance(r2, (int, float)) else 0,
        title=dict(text="R² (test)", font=dict(size=16)),
        number=dict(valueformat=".4f", font=dict(size=40)),
        domain=dict(x=[0.67, 1.0], y=[0, 1]),
    ))
    fig.update_layout(
        title="Best-Performing Production Model",
        template="plotly_dark", height=280,
    )
    return fig
