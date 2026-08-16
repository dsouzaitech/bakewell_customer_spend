"""
src.prediction.exporter
========================
CSV report exporter for predictions -- Phase 8.

``PredictionExporter``
    Writes a CSV file to ``reports/predictions/{session_id}/predictions.csv``.

    Output columns:
        customer_id, predicted_spend, prediction_year, prediction_month,
        model_name, model_version, algorithm, mlflow_run_id,
        inference_run_id, predicted_at

    Also supports writing a summary CSV (top-N customers by predicted spend)
    and a monthly-level aggregation CSV.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.utils.logging import get_logger

if TYPE_CHECKING:
    from src.prediction.pipeline import PredictionResult

logger = get_logger(__name__)


class PredictionExporter:
    """
    Exports prediction results to CSV files.

    Parameters
    ----------
    report_dir:
        Root directory for prediction exports.  Default ``"reports/predictions"``.
    """

    def __init__(self, report_dir: str | Path = "reports/predictions") -> None:
        self.report_dir = Path(report_dir)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def export(self, result: "PredictionResult") -> Path:
        """
        Write the full prediction CSV and return the file path.

        File path: ``{report_dir}/{inference_run_id}/predictions.csv``

        Parameters
        ----------
        result:
            :class:`~src.prediction.pipeline.PredictionResult` from the pipeline.

        Returns
        -------
        Path to the written CSV.
        """
        out_dir = self.report_dir / result.inference_run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "predictions.csv"

        result.prediction_df.to_csv(str(out_path), index=False)
        logger.info("[Exporter] Predictions CSV -> {p}", p=out_path)

        # Also write a summary (top 50 by predicted spend)
        self._export_top_n(result.prediction_df, out_dir, n=50)

        # Monthly aggregation
        self._export_monthly_summary(result, out_dir)

        return out_path

    def export_dataframe(
        self, df: pd.DataFrame, filename: str = "predictions.csv"
    ) -> Path:
        """
        Export an arbitrary DataFrame as CSV (convenience method).

        Returns
        -------
        Path
        """
        self.report_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.report_dir / filename
        df.to_csv(str(out_path), index=False)
        logger.info("[Exporter] DataFrame CSV -> {p}", p=out_path)
        return out_path

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _export_top_n(
        self,
        df: pd.DataFrame,
        out_dir: Path,
        n: int = 50,
    ) -> Path:
        """Write top-N customers by predicted_spend to a separate CSV."""
        top = df.nlargest(n, "predicted_spend") if "predicted_spend" in df.columns else df.head(n)
        top_path = out_dir / f"top_{n}_customers.csv"
        top.to_csv(str(top_path), index=False)
        return top_path

    def _export_monthly_summary(
        self,
        result: "PredictionResult",
        out_dir: Path,
    ) -> Path:
        """Write a single-row monthly aggregation summary."""
        import numpy as np

        preds = result.predictions
        summary = pd.DataFrame([{
            "inference_run_id":    result.inference_run_id,
            "model_name":          result.model_name,
            "model_version":       result.model_version,
            "algorithm":           result.algorithm,
            "prediction_year":     result.prediction_year,
            "prediction_month":    result.prediction_month,
            "n_customers":         result.batch_size,
            "total_predicted_spend":  float(np.sum(preds)),
            "mean_predicted_spend":   float(np.mean(preds)),
            "median_predicted_spend": float(np.median(preds)),
            "p90_predicted_spend":    float(np.percentile(preds, 90)),
            "inference_duration_s":   round(result.inference_duration_s, 4),
        }])
        summary_path = out_dir / "monthly_summary.csv"
        summary.to_csv(str(summary_path), index=False)
        return summary_path
