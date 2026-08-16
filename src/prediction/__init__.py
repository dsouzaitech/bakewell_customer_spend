"""
src.prediction
===============
Production prediction pipeline -- Phase 8.

Public exports:
    PredictionPipeline      -- main orchestrator (batch + single)
    PredictionResult        -- prediction output dataclass
    ProductionModelLoader   -- MLflow Registry model loader
    LoadedModel             -- loaded model container
    FeaturePreprocessor     -- MySQL feature loader + preprocessing
    PreprocessedFeatures    -- feature matrix container
    InputValidator          -- pre-inference validation
    ValidationResult        -- validation outcome
    PredictionStore         -- MySQL DML for monthly_predictions
    PredictionExporter      -- CSV export helper
    InferenceLogger         -- MLflow inference metadata logger
"""

from src.prediction.exporter import PredictionExporter
from src.prediction.inference_logger import InferenceLogger
from src.prediction.loader import LoadedModel, ProductionModelLoader
from src.prediction.pipeline import PredictionPipeline, PredictionResult
from src.prediction.preprocessor import FeaturePreprocessor, PreprocessedFeatures
from src.prediction.store import PredictionStore
from src.prediction.validator import InputValidator, ValidationResult

__all__ = [
    "PredictionPipeline",
    "PredictionResult",
    "ProductionModelLoader",
    "LoadedModel",
    "FeaturePreprocessor",
    "PreprocessedFeatures",
    "InputValidator",
    "ValidationResult",
    "PredictionStore",
    "PredictionExporter",
    "InferenceLogger",
]
