"""
src.prediction.pipeline
========================
Production prediction pipeline -- Phase 8.

``PredictionResult``
    Carries predictions for all scored customers with metadata.

``PredictionPipeline``
    Orchestrates the full inference workflow:

    1. Load Production model from the MLflow Registry (via
       :class:`~src.prediction.loader.ProductionModelLoader`).
    2. Prepare features (via
       :class:`~src.prediction.preprocessor.FeaturePreprocessor`).
    3. Validate inputs (via
       :class:`~src.prediction.validator.InputValidator`).
    4. Score: call ``model.predict(X)`` and attach predictions to customer IDs.
    5. Log inference metadata to MLflow (via
       :class:`~src.prediction.inference_logger.InferenceLogger`).
    6. Persist predictions to MySQL ``monthly_predictions`` (via
       :class:`~src.prediction.store.PredictionStore`).
    7. Export CSV report (via
       :class:`~src.prediction.exporter.PredictionExporter`).

    Supports:
        ``predict_batch()`` -- all or selected customers
        ``predict_single()`` -- one customer by ID

No joblib calls.  All model I/O is through the MLflow pyfunc interface.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from src.mlflow.mlflow_manager import MLflowManager
from src.prediction.loader import LoadedModel, ProductionModelLoader
from src.prediction.preprocessor import FeaturePreprocessor, PreprocessedFeatures
from src.prediction.validator import InputValidator, ValidationResult
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class PredictionResult:
    """
    Predictions for one inference batch.

    Attributes
    ----------
    customer_ids:       Ordered list of scored customer IDs.
    predictions:        Numpy array of predicted spend (one per customer).
    prediction_df:      DataFrame with customer_id, predicted_spend, metadata.
    model_name:         Registered model name.
    model_version:      Registry version string.
    mlflow_run_id:      Source MLflow run UUID.
    training_run_id:    ``training_metrics.run_id`` FK (may be None).
    algorithm:          Algorithm tag.
    inference_run_id:   Unique identifier for this inference batch (ISO ts).
    prediction_year:    Calendar year for the prediction label.
    prediction_month:   Calendar month (1-12) for the prediction label.
    inference_duration_s: Wall-clock seconds for the inference call.
    batch_size:         Number of customers scored.
    validation_result:  :class:`ValidationResult` from the pre-inference check.
    csv_path:           Path to the exported CSV (may be None).
    """

    customer_ids: list[int]
    predictions: np.ndarray
    prediction_df: pd.DataFrame
    model_name: str
    model_version: str
    mlflow_run_id: str
    training_run_id: str | None
    algorithm: str
    inference_run_id: str
    prediction_year: int
    prediction_month: int
    inference_duration_s: float
    batch_size: int
    validation_result: ValidationResult | None = None
    csv_path: Any = None  # Path | None


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class PredictionPipeline:
    """
    Reusable production prediction pipeline.

    Parameters
    ----------
    engine:
        SQLAlchemy engine connected to the Bakewell database.
    mlflow_manager:
        Configured :class:`~src.mlflow.mlflow_manager.MLflowManager`.
    model_name:
        Registered model name.  Defaults to config value.
    stage:
        Registry stage.  Default ``"Production"``.
    report_dir:
        Root directory for CSV exports.  Default ``"reports/predictions"``.
    save_to_db:
        If True, INSERT predictions into ``monthly_predictions``.
    export_csv:
        If True, export predictions as a CSV file.
    log_to_mlflow:
        If True, log inference metadata to MLflow.
    horizon_days:
        Used to determine the prediction month window.  Default 90.
    """

    def __init__(
        self,
        engine: Engine,
        mlflow_manager: MLflowManager,
        model_name: str | None = None,
        stage: str = "Production",
        report_dir: str = "reports/predictions",
        save_to_db: bool = True,
        export_csv: bool = True,
        log_to_mlflow: bool = True,
        horizon_days: int = 90,
    ) -> None:
        self.engine = engine
        self.mlflow_manager = mlflow_manager
        self.model_name = model_name or mlflow_manager.config.registered_model_name
        self.stage = stage
        self.report_dir = report_dir
        self.save_to_db = save_to_db
        self.export_csv = export_csv
        self.log_to_mlflow = log_to_mlflow
        self.horizon_days = horizon_days

        # Lazy-loaded model (cached after first load)
        self._loaded_model: LoadedModel | None = None

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def predict_batch(
        self,
        customer_ids: list[int] | None = None,
        prediction_year: int | None = None,
        prediction_month: int | None = None,
    ) -> PredictionResult:
        """
        Score all (or selected) customers.

        Parameters
        ----------
        customer_ids:
            Specific IDs to score.  ``None`` scores all customers.
        prediction_year:
            Target label year.  Defaults to next calendar month's year.
        prediction_month:
            Target label month (1-12).  Defaults to next calendar month.

        Returns
        -------
        PredictionResult
        """
        return self._run_inference(
            customer_ids=customer_ids,
            prediction_year=prediction_year,
            prediction_month=prediction_month,
        )

    def predict_single(
        self,
        customer_id: int,
        prediction_year: int | None = None,
        prediction_month: int | None = None,
    ) -> PredictionResult:
        """
        Score a single customer.

        Parameters
        ----------
        customer_id:
            Customer ID to score.
        prediction_year, prediction_month:
            Optional prediction label.

        Returns
        -------
        PredictionResult (batch_size == 1)
        """
        return self._run_inference(
            customer_ids=[customer_id],
            prediction_year=prediction_year,
            prediction_month=prediction_month,
        )

    def load_model(self) -> LoadedModel:
        """
        Ensure the Production model is loaded and return it.

        Caches after the first call so subsequent predictions reuse the loaded
        model without re-fetching from the Registry.
        """
        if self._loaded_model is None:
            loader = ProductionModelLoader(
                manager=self.mlflow_manager,
                model_name=self.model_name,
                stage=self.stage,
            )
            self._loaded_model = loader.load()
        return self._loaded_model

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _run_inference(
        self,
        customer_ids: list[int] | None,
        prediction_year: int | None,
        prediction_month: int | None,
    ) -> PredictionResult:
        """Core inference execution."""
        from src.prediction.exporter import PredictionExporter
        from src.prediction.inference_logger import InferenceLogger
        from src.prediction.store import PredictionStore

        inference_run_id = datetime.now().strftime("%Y%m%dT%H%M%S")

        # Determine prediction month labels
        pred_year, pred_month = self._resolve_prediction_period(
            prediction_year, prediction_month
        )

        # Load model (cached)
        loaded = self.load_model()

        # Prepare features
        preprocessor = FeaturePreprocessor(
            engine=self.engine,
            reference_feature_names=loaded.feature_names or None,
        )
        features = preprocessor.prepare(customer_ids=customer_ids)

        # Validate
        validator = InputValidator(
            expected_feature_count=len(loaded.feature_names) if loaded.feature_names else 0,
            expected_feature_names=loaded.feature_names or None,
        )
        val_result = validator.validate(features)
        if not val_result.is_valid:
            raise ValueError(
                f"Input validation failed: {val_result.error_summary()}"
            )

        # Score
        t_start = time.perf_counter()
        raw_preds = loaded.predict(features.X)
        inference_duration = time.perf_counter() - t_start

        preds = np.asarray(raw_preds, dtype=float).ravel()
        cids  = features.customer_ids

        # Build result DataFrame
        pred_df = pd.DataFrame({
            "customer_id":       cids,
            "predicted_spend":   preds,
            "prediction_year":   pred_year,
            "prediction_month":  pred_month,
            "model_name":        loaded.model_name,
            "model_version":     loaded.model_version,
            "mlflow_run_id":     loaded.mlflow_run_id,
            "algorithm":         loaded.algorithm,
            "inference_run_id":  inference_run_id,
            "predicted_at":      datetime.now().isoformat(),
        })

        result = PredictionResult(
            customer_ids=cids,
            predictions=preds,
            prediction_df=pred_df,
            model_name=loaded.model_name,
            model_version=loaded.model_version,
            mlflow_run_id=loaded.mlflow_run_id,
            training_run_id=loaded.training_run_id,
            algorithm=loaded.algorithm,
            inference_run_id=inference_run_id,
            prediction_year=pred_year,
            prediction_month=pred_month,
            inference_duration_s=inference_duration,
            batch_size=len(cids),
            validation_result=val_result,
        )

        logger.info(
            "[Pipeline] Scored {n} customers in {t:.3f}s "
            "(model={m} v{v}, period={y}-{mo:02d})",
            n=len(cids), t=inference_duration,
            m=loaded.model_name, v=loaded.model_version,
            y=pred_year, mo=pred_month,
        )

        # Persist to MySQL
        if self.save_to_db:
            store = PredictionStore(self.engine)
            n_upserted = store.upsert(result)
            logger.info("[Pipeline] Upserted {n} rows -> monthly_predictions", n=n_upserted)

        # Export CSV
        if self.export_csv:
            exporter = PredictionExporter(report_dir=self.report_dir)
            csv_path = exporter.export(result)
            result.csv_path = csv_path
            logger.info("[Pipeline] CSV exported -> {p}", p=csv_path)

        # Log inference metadata to MLflow
        if self.log_to_mlflow:
            inf_logger = InferenceLogger(self.mlflow_manager)
            inf_logger.log(result)

        return result

    def _resolve_prediction_period(
        self, year: int | None, month: int | None
    ) -> tuple[int, int]:
        """Default to the next calendar month if not specified."""
        if year is not None and month is not None:
            return year, month
        from datetime import date, timedelta
        next_month_date = date.today().replace(day=1) + timedelta(days=32)
        return next_month_date.year, next_month_date.month
