"""
src.dashboard.orchestrator
===========================
``DashboardOrchestrator``
    Top-level runner for the Business Analytics Dashboard (Phase 10).

    Workflow
    --------
    1. Fetch all business data from MySQL via ``src.dashboard.data.business``.
    2. Fetch all MLflow data via ``src.dashboard.data.mlflow_data``.
    3. Build every chart via the ``charts/`` modules.
    4. Assemble sections into a ``DashboardBuilder``.
    5. Export combined + per-section HTML via ``DashboardExporter``.

    All chart-generation and data-fetch errors are caught individually so one
    failing chart never blocks the rest of the dashboard from generating.

``DashboardRunSummary``
    Dataclass returned by ``run()``.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from sqlalchemy import Engine

from src.dashboard.builder import DashboardBuilder
from src.dashboard.data import business as biz
from src.dashboard.data import mlflow_data as mld
from src.dashboard.exporter import DashboardExporter, ExportResult
from src.mlflow.mlflow_manager import MLflowManager
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DashboardRunSummary:
    run_id: str
    export_result: ExportResult | None
    sections_built: int
    figures_built: int
    errors: list[str] = field(default_factory=list)
    generated_at: str = ""

    def __post_init__(self) -> None:
        if not self.generated_at:
            self.generated_at = datetime.now().isoformat(timespec="seconds")


class DashboardOrchestrator:
    """
    Builds and exports the full Business Analytics Dashboard.

    Parameters
    ----------
    engine:
        SQLAlchemy engine (MySQL).
    mlflow_manager:
        Configured :class:`~src.mlflow.mlflow_manager.MLflowManager`.
    report_dir:
        Root output directory.  Default ``"reports/dashboards"``.
    include_plotlyjs:
        ``"cdn"`` or ``True`` (offline).
    """

    def __init__(
        self,
        engine: Engine,
        mlflow_manager: MLflowManager,
        report_dir: str | Path = "reports/dashboards",
        include_plotlyjs: str | bool = "cdn",
    ) -> None:
        self.engine = engine
        self.mlflow_manager = mlflow_manager
        self.report_dir = Path(report_dir)
        self.include_plotlyjs = include_plotlyjs
        self._errors: list[str] = []

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def run(self) -> DashboardRunSummary:
        """
        Execute the full dashboard generation pipeline.

        Returns
        -------
        DashboardRunSummary
        """
        run_id = datetime.now().strftime("%Y%m%dT%H%M%S")
        logger.info("[Dashboard] Starting generation (run_id={r})", r=run_id)
        self._errors = []

        # ── Data fetch ────────────────────────────────────────────────────────
        tracking_uri = self.mlflow_manager.config.tracking_uri

        data = self._fetch_all_data(tracking_uri)

        # ── Build sections ────────────────────────────────────────────────────
        builder = DashboardBuilder()
        self._build_revenue_section(builder, data)
        self._build_customer_section(builder, data)
        self._build_regional_section(builder, data)
        self._build_categories_section(builder, data)
        self._build_forecast_section(builder, data)
        self._build_features_section(builder, data)
        self._build_mlflow_section(builder, data, tracking_uri)

        # ── Export ────────────────────────────────────────────────────────────
        exporter = DashboardExporter(
            report_dir=self.report_dir,
            include_plotlyjs=self.include_plotlyjs,
        )
        try:
            export_result = exporter.export_all(builder, run_id=run_id)
        except Exception as exc:
            logger.error("[Dashboard] Export failed: {e}", e=exc)
            self._errors.append(f"Export: {exc}")
            export_result = None

        summary = DashboardRunSummary(
            run_id=run_id,
            export_result=export_result,
            sections_built=builder.section_count(),
            figures_built=builder.figure_count(),
            errors=list(self._errors),
        )
        logger.info(
            "[Dashboard] Complete — {s} sections, {f} figures, {e} error(s).",
            s=summary.sections_built, f=summary.figures_built, e=len(self._errors),
        )
        return summary

    # -------------------------------------------------------------------------
    # Data fetch
    # -------------------------------------------------------------------------

    def _fetch_all_data(self, tracking_uri: str) -> dict:
        """Fetch all data sources into a dict. Never raises."""
        def safe(fn, *args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                self._errors.append(f"{fn.__name__}: {exc}")
                logger.warning("[Dashboard] Data fetch error ({fn}): {e}",
                               fn=fn.__name__, e=exc)
                import pandas as pd
                return pd.DataFrame()

        return {
            "monthly_revenue":   safe(biz.get_monthly_revenue,       self.engine),
            "customer_spend":    safe(biz.get_customer_spend,         self.engine),
            "top_customers":     safe(biz.get_top_customers,          self.engine),
            "segmentation":      safe(biz.get_customer_segmentation,  self.engine),
            "regional":          safe(biz.get_regional_analysis,      self.engine),
            "categories":        safe(biz.get_product_categories,     self.engine),
            "category_trend":    safe(biz.get_category_trend,         self.engine),
            "spend_dist":        safe(biz.get_spend_distribution,     self.engine),
            "forecast":          safe(biz.get_forecast_trends,        self.engine),
            "actual_revenue":    safe(biz.get_actual_revenue_monthly, self.engine),
            "feature_stats":     safe(biz.get_feature_column_stats,   self.engine),
            "model_evals":       safe(biz.get_model_evaluations,      self.engine),
            "training_metrics":  safe(biz.get_training_metrics,       self.engine),
            # MLflow
            "mlflow_experiments":  safe(mld.get_experiments,          tracking_uri),
            "mlflow_history":      safe(mld.get_training_history,     tracking_uri),
            "mlflow_models":       safe(mld.get_registered_models,    tracking_uri),
            "mlflow_versions":     safe(mld.get_model_versions,       tracking_uri,
                                        self.mlflow_manager.config.registered_model_name),
            "mlflow_comparison":   safe(mld.get_model_comparison,     tracking_uri),
            "mlflow_best":         safe(mld.get_best_model,           tracking_uri),
        }

    # -------------------------------------------------------------------------
    # Section builders
    # -------------------------------------------------------------------------

    def _safe_fig(self, fn, *args):
        """Call a chart function; return an empty figure on error."""
        try:
            return fn(*args)
        except Exception as exc:
            self._errors.append(f"{fn.__name__}: {exc}")
            logger.warning("[Dashboard] Chart error ({fn}): {e}",
                           fn=fn.__name__, e=exc)
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.update_layout(title=f"{fn.__name__} — Error",
                              template="plotly_dark", height=300,
                              annotations=[dict(text=str(exc)[:120], x=0.5, y=0.5,
                                               showarrow=False, xref="paper", yref="paper")])
            return fig

    def _build_revenue_section(self, builder, data):
        from src.dashboard.charts import revenue as R
        d = data["monthly_revenue"]
        figs = [
            self._safe_fig(R.revenue_over_time, d),
            self._safe_fig(R.revenue_aov_trend, d),
            self._safe_fig(R.revenue_mom_growth, d),
        ]
        builder.add_section(
            "Monthly Revenue",
            figs,
            "Revenue trends, average order value, and month-over-month growth.",
        )

    def _build_customer_section(self, builder, data):
        from src.dashboard.charts import customer as C
        figs = [
            self._safe_fig(C.top_customers_bar,    data["top_customers"]),
            self._safe_fig(C.customer_spend_scatter, data["customer_spend"]),
            self._safe_fig(C.segment_distribution, data["segmentation"]),
            self._safe_fig(C.segment_spend_box,    data["segmentation"]),
            self._safe_fig(C.rfm_3d_scatter,       data["segmentation"]),
        ]
        builder.add_section(
            "Customer Spend & Segmentation",
            figs,
            "Top customers, spend patterns, and RFM-based customer segments.",
        )

    def _build_regional_section(self, builder, data):
        from src.dashboard.charts import regional as Reg
        d = data["regional"]
        figs = [
            self._safe_fig(Reg.regional_revenue_bar,         d),
            self._safe_fig(Reg.regional_pie,                 d),
            self._safe_fig(Reg.regional_aov_bar,             d),
            self._safe_fig(Reg.regional_customers_scatter,   d),
        ]
        builder.add_section(
            "Regional Analysis",
            figs,
            "Revenue, orders, and AOV broken down by region.",
        )

    def _build_categories_section(self, builder, data):
        from src.dashboard.charts import categories as Cat
        figs = [
            self._safe_fig(Cat.category_revenue_bar,  data["categories"]),
            self._safe_fig(Cat.category_pie,          data["categories"]),
            self._safe_fig(Cat.category_trend_lines,  data["category_trend"]),
            self._safe_fig(Cat.category_aov_bubble,   data["categories"]),
        ]
        builder.add_section(
            "Product Categories",
            figs,
            "Revenue share, category trends, and AOV by product category.",
        )

    def _build_forecast_section(self, builder, data):
        from src.dashboard.charts import forecast as Fc
        figs = [
            self._safe_fig(Fc.forecast_trend,        data["forecast"], data["actual_revenue"]),
            self._safe_fig(Fc.forecast_band,         data["forecast"]),
            self._safe_fig(Fc.forecast_customer_count, data["forecast"]),
            self._safe_fig(Fc.spend_histogram,       data["spend_dist"]),
            self._safe_fig(Fc.spend_percentile_box,  data["spend_dist"]),
            self._safe_fig(Fc.spend_violin,          data["spend_dist"]),
        ]
        builder.add_section(
            "Forecast Trends & Spend Distribution",
            figs,
            "Predicted spend trends, forecast vs actuals, and customer spend distributions.",
        )

    def _build_features_section(self, builder, data):
        from src.dashboard.charts import features as Ft
        figs = [
            self._safe_fig(Ft.feature_importance_bar,     data["feature_stats"]),
            self._safe_fig(Ft.model_metrics_comparison,   data["model_evals"]),
            self._safe_fig(Ft.model_training_history,     data["training_metrics"]),
        ]
        builder.add_section(
            "Feature Importance",
            figs,
            "Feature significance and model performance metrics from training.",
        )

    def _build_mlflow_section(self, builder, data, tracking_uri):
        from src.dashboard.charts import mlflow_charts as Ml
        best = data["mlflow_best"] if isinstance(data["mlflow_best"], dict) else {}
        figs = [
            self._safe_fig(Ml.best_model_card,          best),
            self._safe_fig(Ml.experiments_table,        data["mlflow_experiments"]),
            self._safe_fig(Ml.training_history_timeline, data["mlflow_history"]),
            self._safe_fig(Ml.training_metrics_table,   data["mlflow_history"]),
            self._safe_fig(Ml.registered_models_table,  data["mlflow_models"]),
            self._safe_fig(Ml.model_versions_timeline,  data["mlflow_versions"]),
            self._safe_fig(Ml.model_comparison_radar,   data["mlflow_comparison"]),
            self._safe_fig(Ml.model_comparison_bar,     data["mlflow_comparison"]),
        ]
        builder.add_section(
            "MLflow — Experiments & Model Registry",
            figs,
            "MLflow experiments, training history, registered models, and model comparison.",
        )
