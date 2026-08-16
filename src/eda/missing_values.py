"""
src.eda.missing_values
======================
Missing value analysis across all major database tables.

For each table the module computes:
- Total row count.
- Per-column null count and null rate (%).
- A colour-coded Seaborn heatmap of the null-rate matrix.
- A Plotly bar chart ranking columns by null rate.
- A CSV and JSON report saved to ``reports/metrics/eda/``.

Output files
------------
``reports/figures/eda/missing_values_heatmap.png``
``reports/figures/eda/missing_values_bar.html``
``reports/metrics/eda/missing_values.json``
``reports/metrics/eda/missing_values.csv``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
from sqlalchemy.orm import Session

from src.eda.base import EDAResult, handle_empty
from src.utils.logging import get_logger
from src.visualization.utils import (
    BakewellTheme,
    FigureFactory,
    save_figure,
)

logger = get_logger(__name__)

# Tables to inspect — (display_name, SQL query)
_TABLE_QUERIES: list[tuple[str, str]] = [
    ("customers",         "SELECT * FROM customers LIMIT 5000"),
    ("products",          "SELECT * FROM products LIMIT 5000"),
    ("transactions",      "SELECT * FROM transactions LIMIT 5000"),
    ("monthly_spend",     "SELECT * FROM monthly_spend LIMIT 5000"),
    ("customer_features", "SELECT * FROM customer_features LIMIT 5000"),
]


def run(
    db: Session,
    figures_dir: Path,
    metrics_dir: Path,
) -> EDAResult:
    """
    Execute missing-value analysis against the live database.

    Parameters
    ----------
    db:
        Active SQLAlchemy session connected to MySQL.
    figures_dir:
        Output directory for figure files.
    metrics_dir:
        Output directory for metric JSON / CSV files.

    Returns
    -------
    EDAResult
        Populated result container.
    """
    result = EDAResult(module="missing_values")
    logger.info("Running missing value analysis")

    # ── Query each table ──────────────────────────────────────────────────────
    null_summary_rows: list[dict] = []

    for table_name, query in _TABLE_QUERIES:
        try:
            df = pd.read_sql(query, db.bind)  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            result.warnings.append(f"Could not query {table_name}: {exc}")
            logger.warning("Skipping {t}: {e}", t=table_name, e=exc)
            continue

        if df.empty:
            result.warnings.append(f"{table_name}: no rows found.")
            continue

        for col in df.columns:
            null_count = int(df[col].isna().sum())
            null_rate = null_count / len(df) if len(df) > 0 else 0.0
            null_summary_rows.append(
                {
                    "table": table_name,
                    "column": col,
                    "total_rows": len(df),
                    "null_count": null_count,
                    "null_rate_pct": round(null_rate * 100, 2),
                }
            )

    if not null_summary_rows:
        return handle_empty(result, figures_dir / "missing_values_heatmap")

    summary_df = pd.DataFrame(null_summary_rows)
    result.dataframes["missing_values"] = summary_df

    # ── Aggregate metrics ─────────────────────────────────────────────────────
    result.metrics["total_columns_analysed"] = len(summary_df)
    result.metrics["columns_with_nulls"] = int((summary_df["null_count"] > 0).sum())
    result.metrics["max_null_rate_pct"] = float(summary_df["null_rate_pct"].max())
    result.metrics["tables_analysed"] = summary_df["table"].nunique()
    result.metrics["by_table"] = (
        summary_df.groupby("table")["null_count"]
        .sum()
        .rename("total_nulls")
        .to_dict()
    )

    # ── Seaborn heatmap ───────────────────────────────────────────────────────
    pivot = summary_df.pivot_table(
        index="table", columns="column", values="null_rate_pct", fill_value=0
    )

    fig_mpl, ax = plt.subplots(
        figsize=(max(14, pivot.shape[1] * 0.8), max(5, pivot.shape[0] * 1.2))
    )
    sns.heatmap(
        pivot,
        ax=ax,
        cmap="YlOrRd",
        annot=True,
        fmt=".1f",
        linewidths=0.4,
        cbar_kws={"label": "Null rate (%)"},
        annot_kws={"size": 8},
    )
    ax.set_title("Missing Value Rate (%) by Table × Column", fontsize=BakewellTheme.TITLE_SIZE, pad=12)
    ax.set_xlabel("Column", fontsize=BakewellTheme.AXIS_LABEL_SIZE)
    ax.set_ylabel("Table", fontsize=BakewellTheme.AXIS_LABEL_SIZE)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0)
    plt.tight_layout()

    heatmap_path = figures_dir / "missing_values_heatmap.png"
    paths = save_figure(fig_mpl, heatmap_path)
    result.figures.extend(paths)

    # ── Plotly bar chart (top 30 columns by null rate) ────────────────────────
    top_nulls = (
        summary_df[summary_df["null_count"] > 0]
        .nlargest(30, "null_rate_pct")
        .copy()
    )
    top_nulls["label"] = top_nulls["table"] + "." + top_nulls["column"]

    if not top_nulls.empty:
        fig_px = px.bar(
            top_nulls,
            x="null_rate_pct",
            y="label",
            orientation="h",
            color="table",
            color_discrete_sequence=BakewellTheme.PALETTE,
            title="Top Columns by Null Rate (%)",
            labels={"null_rate_pct": "Null Rate (%)", "label": "Table.Column"},
            text="null_rate_pct",
        )
        fig_px.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_px.update_layout(
            height=max(400, len(top_nulls) * 24),
            yaxis=dict(autorange="reversed"),
            showlegend=True,
        )
        bar_paths = save_figure(fig_px, figures_dir / "missing_values_bar")
        result.figures.extend(bar_paths)

    # ── Plotly summary table ──────────────────────────────────────────────────
    from src.visualization.utils import build_summary_table

    table_fig = build_summary_table(
        summary_df[summary_df["null_count"] > 0][["table", "column", "total_rows", "null_count", "null_rate_pct"]],
        title="Columns with Missing Values",
        highlight_col="null_rate_pct",
    )
    tbl_paths = save_figure(table_fig, figures_dir / "missing_values_table")
    result.figures.extend(tbl_paths)

    # ── Persist reports ───────────────────────────────────────────────────────
    result.save_metrics_json(metrics_dir / "missing_values.json")
    result.save_dataframe_csv("missing_values", metrics_dir / "missing_values.csv")

    logger.success(
        "Missing value analysis complete: {cols} columns, {nulls} have nulls",
        cols=result.metrics["total_columns_analysed"],
        nulls=result.metrics["columns_with_nulls"],
    )
    return result
