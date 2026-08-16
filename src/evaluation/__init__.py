"""
src.evaluation
===============
Model evaluation package -- Phase 7.

Public exports:
    EvaluationOrchestrator   -- full evaluation pipeline
    ModelEvaluationResult    -- per-model evaluation output
    EvaluationMetrics        -- RMSE/MAE/MAPE/R2 dataclass
    EvaluationStore          -- MySQL persistence
    compute_metrics          -- module-level metric computation
    compute_shap             -- SHAP values (convenience wrapper)
    SHAPExplainer            -- class-based SHAP interface
    ReportSummary            -- paths to generated report artifacts
"""

from src.evaluation.evaluator import EvaluationOrchestrator, ModelEvaluationResult
from src.evaluation.metrics import EvaluationMetrics, compute_metrics
from src.evaluation.reporter import ReportSummary
from src.evaluation.shap_explainer import SHAPExplainer, compute_shap
from src.evaluation.store import EvaluationStore

__all__ = [
    "EvaluationOrchestrator",
    "ModelEvaluationResult",
    "EvaluationMetrics",
    "EvaluationStore",
    "ReportSummary",
    "SHAPExplainer",
    "compute_metrics",
    "compute_shap",
]
