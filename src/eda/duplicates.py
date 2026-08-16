"""
src.eda.duplicates
==================
Duplicate detection across all major tables.

Checks performed
----------------
customers
    Duplicate ``email`` values; duplicate ``external_id`` values.
products
    Duplicate ``sku`` values.
transactions
    Duplicate ``external_ref`` values; exact-duplicate rows on
    (customer_id, product_id, transaction_date, amount).
monthly_spend
    Duplicate (customer_id, year, month) combinations.

Output files
------------
``reports/figures/eda/duplicates_bar.html``
``reports/metrics/eda/duplicates.json``
``reports/metrics/eda/duplicates.csv``
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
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


# Each check: (check_name, SQL that returns duplicate rows with a count column)
_CHECKS: list[tuple[str, str]] = [
    (
        "customers.email",
        """
        SELECT email AS duplicate_value, COUNT(*) AS occurrences
        FROM customers
        GROUP BY email
        HAVING COUNT(*) > 1
        ORDER BY occurrences DESC
        LIMIT 100
        """,
    ),
    (
        "customers.external_id",
        """
        SELECT external_id AS duplicate_value, COUNT(*) AS occurrences
        FROM customers
        WHERE external_id IS NOT NULL
        GROUP BY external_id
        HAVING COUNT(*) > 1
        ORDER BY occurrences DESC
        LIMIT 100
        """,
    ),
    (
        "products.sku",
        """
        SELECT sku AS duplicate_value, COUNT(*) AS occurrences
        FROM products
        GROUP BY sku
        HAVING COUNT(*) > 1
        ORDER BY occurrences DESC
        LIMIT 100
        """,
    ),
    (
        "transactions.external_ref",
        """
        SELECT external_ref AS duplicate_value, COUNT(*) AS occurrences
        FROM transactions
        WHERE external_ref IS NOT NULL
        GROUP BY external_ref
        HAVING COUNT(*) > 1
        ORDER BY occurrences DESC
        LIMIT 100
        """,
    ),
    (
        "transactions.exact_duplicate",
        """
        SELECT CONCAT(customer_id,'|',COALESCE(product_id,'NULL'),'|',
                      DATE(transaction_date),'|',amount) AS duplicate_value,
               COUNT(*) AS occurrences
        FROM transactions
        GROUP BY customer_id, product_id, DATE(transaction_date), amount
        HAVING COUNT(*) > 1
        ORDER BY occurrences DESC
        LIMIT 100
        """,
    ),
    (
        "monthly_spend.customer_month",
        """
        SELECT CONCAT(customer_id,'|',year,'|',month) AS duplicate_value,
               COUNT(*) AS occurrences
        FROM monthly_spend
        GROUP BY customer_id, year, month
        HAVING COUNT(*) > 1
        ORDER BY occurrences DESC
        LIMIT 100
        """,
    ),
]


def run(
    db: Session,
    figures_dir: Path,
    metrics_dir: Path,
) -> EDAResult:
    """
    Run duplicate detection across all major tables.

    Parameters
    ----------
    db:
        Active SQLAlchemy session.
    figures_dir / metrics_dir:
        Output directories for figures and metric files.

    Returns
    -------
    EDAResult
    """
    result = EDAResult(module="duplicates")
    logger.info("Running duplicate detection")

    summary_rows: list[dict] = []

    for check_name, query in _CHECKS:
        try:
            df = pd.read_sql(text(query), db.bind)  # type: ignore[arg-type]
            dup_count = len(df)
            extra_rows = int(df["occurrences"].sum() - dup_count) if not df.empty else 0
            summary_rows.append(
                {
                    "check": check_name,
                    "duplicate_keys": dup_count,
                    "extra_rows": extra_rows,
                    "status": "⚠ Issues found" if dup_count > 0 else "✓ Clean",
                }
            )
        except Exception as exc:  # noqa: BLE001
            result.warnings.append(f"Check '{check_name}' failed: {exc}")
            logger.warning("Duplicate check {c} failed: {e}", c=check_name, e=exc)
            summary_rows.append(
                {"check": check_name, "duplicate_keys": -1, "extra_rows": -1, "status": "Error"}
            )

    if not summary_rows:
        return handle_empty(result, figures_dir / "duplicates_bar")

    summary_df = pd.DataFrame(summary_rows)
    result.dataframes["duplicates"] = summary_df
    result.metrics["total_checks"] = len(summary_df)
    result.metrics["checks_with_issues"] = int((summary_df["duplicate_keys"] > 0).sum())
    result.metrics["total_duplicate_keys"] = int(
        summary_df[summary_df["duplicate_keys"] > 0]["duplicate_keys"].sum()
    )
    result.metrics["total_extra_rows"] = int(
        summary_df[summary_df["extra_rows"] > 0]["extra_rows"].sum()
    )
    result.metrics["data_quality_score_pct"] = round(
        100 * (1 - result.metrics["checks_with_issues"] / result.metrics["total_checks"]), 1
    )

    # ── Plotly bar chart ──────────────────────────────────────────────────────
    colours = [
        "#C73E1D" if row["duplicate_keys"] > 0 else "#44BBA4"
        for _, row in summary_df.iterrows()
    ]
    fig = FigureFactory.plotly(title="Duplicate Keys Detected by Check")
    fig.add_trace(
        go.Bar(
            x=summary_df["check"],
            y=summary_df["duplicate_keys"].clip(lower=0),
            marker_color=colours,
            text=summary_df["duplicate_keys"].clip(lower=0),
            textposition="outside",
            name="Duplicate keys",
        )
    )
    fig.update_layout(
        xaxis_title="Check",
        yaxis_title="Duplicate Key Count",
        showlegend=False,
        xaxis_tickangle=-30,
    )
    bar_paths = save_figure(fig, figures_dir / "duplicates_bar")
    result.figures.extend(bar_paths)

    # ── Summary table ─────────────────────────────────────────────────────────
    tbl_fig = build_summary_table(summary_df, title="Duplicate Detection Summary")
    tbl_paths = save_figure(tbl_fig, figures_dir / "duplicates_table")
    result.figures.extend(tbl_paths)

    # ── Persist ───────────────────────────────────────────────────────────────
    result.save_metrics_json(metrics_dir / "duplicates.json")
    result.save_dataframe_csv("duplicates", metrics_dir / "duplicates.csv")

    logger.success(
        "Duplicate detection complete: {issues}/{total} checks have issues",
        issues=result.metrics["checks_with_issues"],
        total=result.metrics["total_checks"],
    )
    return result
