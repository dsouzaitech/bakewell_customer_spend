"""
src.mlflow
==========
MLflow integration layer for the Bakewell platform.

Status: PREPARED (Phase 5 refactor) -- implementation begins in Phase 6.

This package provides the configuration, experiment tracking, model registry,
and artifact logging interfaces that will be activated in Phase 6.

All classes are importable now but perform no MLflow operations until
Phase 6 wires them into the training pipeline.

Sub-modules
-----------
mlflow_manager      MLflowConfig dataclass + MLflowManager (configuration hub).
experiment_tracker  ExperimentTracker stub (Phase 6: mlflow.start_run wrapper).
model_registry      BakewellModelRegistry stub (Phase 6: mlflow.register_model).
artifact_logger     ArtifactLogger stub (Phase 6: log_params, log_metrics, log_artifact).
"""

from src.mlflow.artifact_logger import ArtifactLogger
from src.mlflow.experiment_tracker import ExperimentTracker
from src.mlflow.mlflow_manager import MLflowConfig, MLflowManager
from src.mlflow.model_registry import BakewellModelRegistry

__all__ = [
    "MLflowConfig",
    "MLflowManager",
    "ExperimentTracker",
    "BakewellModelRegistry",
    "ArtifactLogger",
]
