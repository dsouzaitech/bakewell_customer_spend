"""
src.mlflow.model_registry
==========================
MLflow Model Registry -- Phase 6 ACTIVATED.

Provides a high-level interface for registering, versioning, and stage-
transitioning models in the MLflow Model Registry.

Naming convention
-----------------
Registered model name is taken from ``MLflowConfig.registered_model_name``
(default: ``"bakewell-spend-predictor"``).

Stage lifecycle:
    None  ->  Staging  ->  Production  ->  Archived
"""

from __future__ import annotations

from dataclasses import dataclass

from src.mlflow.mlflow_manager import MLflowManager
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RegisteredModelVersion:
    """Represents a version in the MLflow Model Registry."""

    name: str
    version: str | None = None
    run_id: str | None = None
    source: str | None = None
    stage: str = "None"
    description: str = ""


class BakewellModelRegistry:
    """
    High-level interface to the MLflow Model Registry.

    Parameters
    ----------
    manager:
        Initialised :class:`~src.mlflow.mlflow_manager.MLflowManager`.
    """

    def __init__(self, manager: MLflowManager) -> None:
        self.manager = manager
        self.model_name = manager.config.registered_model_name

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def register_model(
        self,
        model_uri: str,
        run_id: str | None = None,
        description: str = "",
        tags: dict[str, str] | None = None,
    ) -> RegisteredModelVersion:
        """
        Register a model URI as a new version.

        Parameters
        ----------
        model_uri:
            URI of the logged model (e.g. ``"runs:/<run_id>/model"``).
        run_id:
            MLflow run ID that produced the model (informational).
        description:
            Human-readable description stored with this version.
        tags:
            Optional dict of tags for the model version.

        Returns
        -------
        RegisteredModelVersion
        """
        if not self.manager.is_enabled():
            return RegisteredModelVersion(name=self.model_name, run_id=run_id)

        import mlflow
        from mlflow.exceptions import MlflowException

        client = self.manager.get_client()

        # Ensure the registered model exists
        try:
            client.create_registered_model(self.model_name, description=description)
            logger.info(
                "[ModelRegistry] Created registered model: {n}", n=self.model_name
            )
        except MlflowException:
            pass  # Already exists

        # Create a new version
        mv = client.create_model_version(
            name=self.model_name,
            source=model_uri,
            run_id=run_id,
            description=description,
            tags=tags,
        )

        # Wait until version is ready
        from mlflow.tracking import MlflowClient
        client.wait_for_model_version_creation(self.model_name, mv.version, timeout=120)

        logger.info(
            "[ModelRegistry] Registered model={n} version={v} (run={r})",
            n=mv.name, v=mv.version, r=run_id,
        )
        return RegisteredModelVersion(
            name=mv.name,
            version=mv.version,
            run_id=run_id,
            source=model_uri,
            stage=mv.current_stage,
            description=description,
        )

    def promote_to_staging(self, version: str) -> RegisteredModelVersion:
        """Transition a model version to Staging."""
        if not self.manager.is_enabled():
            return RegisteredModelVersion(name=self.model_name, version=version, stage="Staging")

        client = self.manager.get_client()
        mv = client.transition_model_version_stage(
            name=self.model_name,
            version=version,
            stage="Staging",
        )
        logger.info(
            "[ModelRegistry] Promoted {n} v{v} -> Staging", n=self.model_name, v=version
        )
        return RegisteredModelVersion(
            name=mv.name, version=mv.version, stage="Staging"
        )

    def promote_to_production(
        self, version: str, archive_existing: bool = True
    ) -> RegisteredModelVersion:
        """Transition a model version to Production."""
        if not self.manager.is_enabled():
            return RegisteredModelVersion(name=self.model_name, version=version, stage="Production")

        client = self.manager.get_client()
        mv = client.transition_model_version_stage(
            name=self.model_name,
            version=version,
            stage="Production",
            archive_existing_versions=archive_existing,
        )
        logger.info(
            "[ModelRegistry] Promoted {n} v{v} -> Production", n=self.model_name, v=version
        )
        return RegisteredModelVersion(
            name=mv.name, version=mv.version, stage="Production"
        )

    def get_latest_version(self, stage: str = "Production") -> RegisteredModelVersion | None:
        """Return the latest model version in the given stage, or None."""
        if not self.manager.is_enabled():
            return None

        client = self.manager.get_client()
        versions = client.get_latest_versions(self.model_name, stages=[stage])
        if not versions:
            return None
        mv = versions[0]
        return RegisteredModelVersion(
            name=mv.name,
            version=mv.version,
            run_id=mv.run_id,
            source=mv.source,
            stage=mv.current_stage,
        )

    def load_production_model(self) -> object | None:
        """Load the current Production model via mlflow.pyfunc."""
        if not self.manager.is_enabled():
            return None

        import mlflow.pyfunc
        model_uri = f"models:/{self.model_name}/Production"
        try:
            model = mlflow.pyfunc.load_model(model_uri)
            logger.info("[ModelRegistry] Loaded production model from {u}", u=model_uri)
            return model
        except Exception as exc:
            logger.warning("[ModelRegistry] Could not load production model: {e}", e=exc)
            return None
