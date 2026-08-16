"""
src.tuning
===========
Hyperparameter optimisation package (Phase 6).

Public exports:
    HyperparameterOptimizer   -- orchestrates Optuna study + MLflow logging
    OptimizationSummary       -- result dataclass
    TrialResult               -- per-trial record
    TuningObjective           -- Optuna callable (one trial -> one MLflow child run)
    TuningStore               -- MySQL persistence for tuning results
    ALL_TUNABLE_MODELS        -- list of supported model names
    build_estimator           -- sample hyperparameters and build estimator
"""

from src.tuning.objective import TuningObjective
from src.tuning.optimizer import (
    HyperparameterOptimizer,
    OptimizationSummary,
    TrialResult,
)
from src.tuning.search_spaces import ALL_TUNABLE_MODELS, build_estimator
from src.tuning.store import TuningStore

__all__ = [
    "HyperparameterOptimizer",
    "OptimizationSummary",
    "TrialResult",
    "TuningObjective",
    "TuningStore",
    "ALL_TUNABLE_MODELS",
    "build_estimator",
]
