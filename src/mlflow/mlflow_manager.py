"""
src.mlflow.mlflow_manager
==========================
MLflow configuration and lifecycle manager -- Phase 6 ACTIVATED.

``MLflowConfig``
    Dataclass holding all MLflow settings.  Loaded from Hydra
    ``config/mlflow.yaml``; environment variables override at runtime.

``MLflowManager``
    Initialises the MLflow tracking URI and experiment.  Returns a live
    ``MlflowClient`` for programmatic experiment / registry access.

Default backend: local SQLite at ``mlruns/mlflow.db``
Default artifacts: ``mlartifacts/`` on the local filesystem.

Environment variable overrides (highest priority over Hydra):
    MLFLOW_TRACKING_URI       -> config.tracking_uri
    MLFLOW_EXPERIMENT_NAME    -> config.experiment_name
    MLFLOW_BACKEND_STORE_URI  -> config.backend_store_uri
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from src.utils.logging import get_logger

if TYPE_CHECKING:
    import mlflow.tracking

logger = get_logger(__name__)

_DEFAULT_TRACKING_URI = "sqlite:///mlruns/mlflow.db"
_DEFAULT_ARTIFACT_LOCATION = "mlartifacts"
_DEFAULT_EXPERIMENT_NAME = "bakewell-spend-intelligence"
_DEFAULT_REGISTERED_MODEL_NAME = "bakewell-spend-predictor"


@dataclass
class MLflowConfig:
    """
    All MLflow connection and experiment settings.

    Attributes
    ----------
    tracking_uri:
        MLflow tracking server URI (SQLite, PostgreSQL, or HTTP).
    artifact_location:
        Root directory / URI for artifact storage.
    experiment_name:
        Name of the MLflow experiment grouping all training runs.
    registered_model_name:
        Name under which production models are registered.
    backend_store_uri:
        Backend store for MLflow metadata (same as tracking_uri for SQLite).
    enabled:
        Master switch -- when False all MLflow operations are no-ops.
    """

    tracking_uri: str = _DEFAULT_TRACKING_URI
    artifact_location: str = _DEFAULT_ARTIFACT_LOCATION
    experiment_name: str = _DEFAULT_EXPERIMENT_NAME
    registered_model_name: str = _DEFAULT_REGISTERED_MODEL_NAME
    backend_store_uri: str = _DEFAULT_TRACKING_URI
    enabled: bool = True

    def __post_init__(self) -> None:
        env_uri = os.getenv("MLFLOW_TRACKING_URI")
        if env_uri:
            self.tracking_uri = env_uri
        env_exp = os.getenv("MLFLOW_EXPERIMENT_NAME")
        if env_exp:
            self.experiment_name = env_exp
        env_backend = os.getenv("MLFLOW_BACKEND_STORE_URI")
        if env_backend:
            self.backend_store_uri = env_backend

    @classmethod
    def from_hydra(cls, cfg: object) -> "MLflowConfig":
        """Build from a Hydra OmegaConf config node (the mlflow sub-tree)."""
        from omegaconf import OmegaConf
        raw = OmegaConf.to_container(cfg, resolve=True)
        fields = cls.__dataclass_fields__  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in raw.items() if k in fields})

    @classmethod
    def default(cls) -> "MLflowConfig":
        return cls()


class MLflowManager:
    """
    Lifecycle manager for the MLflow connection.

    Phase 6: fully activated.
    - ``initialize()`` calls ``mlflow.set_tracking_uri`` and
      ``mlflow.set_experiment``.
    - ``get_client()`` returns a live ``MlflowClient``.

    Parameters
    ----------
    config:
        :class:`MLflowConfig` instance.  Defaults to local SQLite config.
    """

    def __init__(self, config: MLflowConfig | None = None) -> None:
        self.config = config or MLflowConfig.default()
        self._initialized = False
        self._experiment_id: str | None = None
        self._ensure_local_dirs()

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def initialize(self) -> None:
        """
        Set the MLflow tracking URI and active experiment.

        Safe to call multiple times (idempotent).
        """
        if not self.config.enabled:
            logger.debug("[MLflowManager] MLflow disabled -- skipping initialization.")
            return

        import mlflow
        mlflow.set_tracking_uri(self.config.tracking_uri)
        experiment = mlflow.set_experiment(self.config.experiment_name)
        self._experiment_id = experiment.experiment_id
        self._initialized = True

        logger.info(
            "[MLflowManager] Initialized: uri={u}, experiment={e} (id={i})",
            u=self.config.tracking_uri,
            e=self.config.experiment_name,
            i=self._experiment_id,
        )

    def get_client(self) -> "mlflow.tracking.MlflowClient":
        """Return a live MlflowClient bound to the configured tracking URI."""
        from mlflow.tracking import MlflowClient
        return MlflowClient(tracking_uri=self.config.tracking_uri)

    def is_enabled(self) -> bool:
        return self.config.enabled

    @property
    def experiment_id(self) -> str | None:
        return self._experiment_id

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _ensure_local_dirs(self) -> None:
        if self.config.tracking_uri.startswith("sqlite:///"):
            db_path = Path(self.config.tracking_uri.replace("sqlite:///", ""))
            db_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path = Path(self.config.artifact_location)
        if not artifact_path.is_absolute() and not self.config.artifact_location.startswith("s3"):
            artifact_path.mkdir(parents=True, exist_ok=True)
