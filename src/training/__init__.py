"""
src.training
============
Model training package -- Phase 5 + MLflow preparation refactor.

Exports
-------
data          TrainingDataLoader, TrainingDataset, DatasetMeta
evaluator     ModelEvaluator, EvaluationResult, CVMetrics, evaluate, aggregate_folds
metrics       MetricsStore
models        ModelRegistry, ModelSpec
persistence   save_model, load_model, load_model_by_run_id, model_path
runner        TrainingRunner, TrainingSummary
trainer       CrossValidationTrainer, ModelResult, FoldResult
"""

from src.training.data import DatasetMeta, TrainingDataLoader, TrainingDataset
from src.training.evaluator import (
    CVMetrics,
    EvaluationResult,
    ModelEvaluator,
    aggregate_folds,
    evaluate,
)
from src.training.metrics import MetricsStore
from src.training.models import ModelRegistry, ModelSpec
from src.training.persistence import (
    load_model,
    load_model_by_run_id,
    model_path,
    save_model,
)
from src.training.runner import TrainingRunner, TrainingSummary
from src.training.trainer import CrossValidationTrainer, FoldResult, ModelResult

__all__ = [
    # data
    "DatasetMeta",
    "TrainingDataLoader",
    "TrainingDataset",
    # evaluator
    "CVMetrics",
    "EvaluationResult",
    "ModelEvaluator",
    "aggregate_folds",
    "evaluate",
    # metrics
    "MetricsStore",
    # models
    "ModelRegistry",
    "ModelSpec",
    # persistence
    "load_model",
    "load_model_by_run_id",
    "model_path",
    "save_model",
    # runner
    "TrainingRunner",
    "TrainingSummary",
    # trainer
    "CrossValidationTrainer",
    "FoldResult",
    "ModelResult",
]
