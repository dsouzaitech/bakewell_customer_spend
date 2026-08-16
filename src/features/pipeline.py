"""
src.features.pipeline
======================
Feature Engineering Pipeline orchestrator.

``FeatureEngineeringPipeline`` is the single entry point for Phase 4.  It:

1. Runs a single base SQL query (all transactions before ``as_of_date``) and
   validates it with :class:`~src.features.base.LeakageGuard`.
2. Passes the raw DataFrame to each of the 9 feature transformers.
3. Merges all per-customer DataFrames into one wide ``FeatureMatrix``.
4. Applies the :class:`~src.features.transformers.scaling.ScalingTransformer`.
5. Optionally runs :class:`~src.features.selection.selector.FeatureSelector`.
6. Delegates persistence to :class:`~src.features.store.FeatureStore`.

Usage
-----
::

    from datetime import date
    from sqlalchemy import create_engine
    from src.features.pipeline import FeatureEngineeringPipeline

    engine = create_engine(...)
    pipeline = FeatureEngineeringPipeline(engine)
    matrix = pipeline.run(as_of_date=date.today())
    print(matrix.summary())
"""

from __future__ import annotations

import time
from datetime import date
from typing import Optional

import pandas as pd
from sqlalchemy import Engine, text
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from src.features.base import FeatureMatrix, LeakageGuard
from src.features.selection.selector import FeatureSelector, SelectionReport
from src.features.transformers import (
    CategoricalEncodingTransformer,
    CustomerLifetimeTransformer,
    GrowthRateTransformer,
    LagFeatureTransformer,
    PurchaseIntervalTransformer,
    PurchaseVelocityTransformer,
    RFMTransformer,
    RollingSpendTransformer,
    TemporalBehaviourTransformer,
)
from src.features.transformers.scaling import ScalingTransformer
from src.utils.logging import get_logger

logger = get_logger(__name__)
console = Console()

# ── Base query ─────────────────────────────────────────────────────────────────
_BASE_QUERY = """
SELECT
    t.customer_id,
    t.transaction_date,
    t.amount,
    t.discount_amount,
    t.amount - t.discount_amount   AS net_amount,
    t.quantity,
    t.channel,
    t.product_id,
    p.category,
    c.acquisition_channel,
    c.country_code,
    c.created_at                   AS customer_created_at
FROM transactions t
LEFT JOIN products p
       ON p.id = t.product_id
INNER JOIN customers c
       ON c.id = t.customer_id
WHERE t.status = 'completed'
  AND t.transaction_date < :as_of_date
ORDER BY t.customer_id, t.transaction_date
"""


class FeatureEngineeringPipeline:
    """
    Orchestrates the full feature engineering workflow.

    Parameters
    ----------
    engine:
        SQLAlchemy engine connected to the Bakewell MySQL database.
    scaling_strategy:
        Passed to :class:`~src.features.transformers.scaling.ScalingTransformer`.
        Default ``"robust"``.
    run_selection:
        Whether to apply variance + correlation feature selection after scaling.
        Default ``True``.
    strict_leakage:
        If ``True``, any leakage violation raises ``DataLeakageError``.
    output_dir:
        Root directory for Parquet output.  Defaults to ``"data/processed"``.
    """

    def __init__(
        self,
        engine: Engine,
        scaling_strategy: str = "robust",
        run_selection: bool = True,
        strict_leakage: bool = True,
        output_dir: str = "data/processed",
    ) -> None:
        self.engine = engine
        self.scaling_strategy = scaling_strategy
        self.run_selection = run_selection
        self.output_dir = output_dir
        self._guard = LeakageGuard(date.today(), strict=strict_leakage)

        # Instantiate all transformers
        self._transformers = [
            RFMTransformer(),
            RollingSpendTransformer(),
            LagFeatureTransformer(),
            GrowthRateTransformer(),
            CustomerLifetimeTransformer(),
            PurchaseIntervalTransformer(),
            PurchaseVelocityTransformer(),
            TemporalBehaviourTransformer(),
            CategoricalEncodingTransformer(),
        ]
        self._scaler = ScalingTransformer(strategy=scaling_strategy)  # type: ignore[arg-type]
        self._selector = FeatureSelector() if run_selection else None

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def run(self, as_of_date: Optional[date] = None) -> FeatureMatrix:
        """
        Execute the full feature engineering pipeline.

        Parameters
        ----------
        as_of_date:
            Observation date.  Defaults to ``date.today()``.

        Returns
        -------
        FeatureMatrix
            Wide feature DataFrame plus provenance metadata.
        """
        as_of_date = as_of_date or date.today()
        self._guard.as_of_date = as_of_date

        logger.info("[Pipeline] Starting feature engineering for as_of_date={d}", d=as_of_date)
        pipeline_start = time.perf_counter()
        warnings: list[str] = []

        # 1. Load raw transactions ─────────────────────────────────────────────
        raw_df = self._load_transactions(as_of_date)
        if raw_df.empty:
            logger.warning("[Pipeline] No transactions found before {d}. Returning empty matrix.", d=as_of_date)
            return FeatureMatrix(
                df=pd.DataFrame(),
                as_of_date=as_of_date,
                warnings=["No transaction data available."],
            )

        # 2. Validate no leakage in loaded data ────────────────────────────────
        self._guard.validate_dataframe(raw_df, label="raw_df loaded from MySQL")

        # 3. Run each transformer ──────────────────────────────────────────────
        transformer_dfs: list[pd.DataFrame] = []
        transformers_run: list[str] = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            for transformer in self._transformers:
                task_id = progress.add_task(f"[cyan]{transformer.name}...", total=None)
                t0 = time.perf_counter()
                try:
                    result_df = transformer.fit_transform(raw_df, as_of_date)
                    if not result_df.empty:
                        transformer_dfs.append(result_df)
                        transformers_run.append(transformer.name)
                    elapsed = time.perf_counter() - t0
                    progress.update(
                        task_id,
                        description=f"[green]✓ {transformer.name} ({elapsed:.1f}s)",
                    )
                except Exception as exc:
                    msg = f"{transformer.name} failed: {exc}"
                    warnings.append(msg)
                    logger.error("[Pipeline] {m}", m=msg)
                    progress.update(task_id, description=f"[red]✗ {transformer.name}")

        # 4. Merge all transformer outputs ─────────────────────────────────────
        if not transformer_dfs:
            logger.error("[Pipeline] All transformers returned empty DataFrames.")
            return FeatureMatrix(df=pd.DataFrame(), as_of_date=as_of_date, warnings=warnings)

        wide_df = transformer_dfs[0]
        for tdf in transformer_dfs[1:]:
            wide_df = wide_df.merge(tdf, on="customer_id", how="outer")

        wide_df = wide_df.reset_index(drop=True)
        logger.info(
            "[Pipeline] Merged feature matrix: {r} customers × {c} features",
            r=len(wide_df), c=len(wide_df.columns) - 1,
        )

        # 5. Scale ─────────────────────────────────────────────────────────────
        wide_df = self._scaler.fit_transform(wide_df, as_of_date)

        # 6. Feature selection ─────────────────────────────────────────────────
        selection_report: Optional[SelectionReport] = None
        if self._selector is not None:
            wide_df, selection_report = self._selector.select(wide_df)

        elapsed_total = time.perf_counter() - pipeline_start
        matrix = FeatureMatrix(
            df=wide_df,
            as_of_date=as_of_date,
            transformers_run=transformers_run,
            warnings=warnings,
            metadata={
                "scaling_strategy": self.scaling_strategy,
                "selection_run": self.run_selection,
                "elapsed_seconds": round(elapsed_total, 2),
                "selection_report": selection_report.summary() if selection_report else None,
            },
        )

        self._print_summary(matrix, selection_report)
        logger.info("[Pipeline] Done in {t:.1f}s — {s}", t=elapsed_total, s=matrix.summary())
        return matrix

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _load_transactions(self, as_of_date: date) -> pd.DataFrame:
        """Execute the base query and return a pandas DataFrame."""
        self._guard.validate_query(_BASE_QUERY, label="base transaction query")

        logger.info("[Pipeline] Loading transactions before {d} from MySQL...", d=as_of_date)
        with self.engine.connect() as conn:
            df = pd.read_sql(
                text(_BASE_QUERY),
                conn,
                params={"as_of_date": as_of_date.isoformat()},
            )
        logger.info("[Pipeline] Loaded {n} transaction rows.", n=len(df))
        return df

    def _print_summary(
        self,
        matrix: FeatureMatrix,
        selection_report: Optional[SelectionReport],
    ) -> None:
        table = Table(title="Feature Engineering Summary", show_header=True)
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Value", style="green")

        table.add_row("As-of date", str(matrix.as_of_date))
        table.add_row("Customers", str(matrix.customer_count))
        table.add_row("Features", str(matrix.feature_count))
        table.add_row("Transformers run", str(len(matrix.transformers_run)))
        table.add_row("Scaling strategy", self.scaling_strategy)
        table.add_row(
            "Warnings", str(len(matrix.warnings)) if matrix.warnings else "None"
        )
        if selection_report:
            table.add_row("Dropped (variance)", str(len(selection_report.dropped_variance)))
            table.add_row("Dropped (corr)", str(len(selection_report.dropped_correlation)))

        console.print(table)
