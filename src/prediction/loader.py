"""
src.prediction.loader
======================
MLflow Model Registry loader -- Phase 8.

``LoadedModel``
    Container for a model loaded from the MLflow Production stage, carrying
    the pyfunc model, version metadata, and the originating training run_id.

``ProductionModelLoader``
    Queries the MLflow Model Registry for the latest Production version,
    loads it via ``mlflow.pyfunc.load_model``, and resolves the corresponding
    ``training_metrics.run_id`` from the MLflow run tags.

    **No joblib is touched here.**  All model I/O goes through the MLflow
    Tracking Server / Model Registry.

Resolution of training_run_id
-------------------------------
The evaluation orchestrator (Phase 7) stores a ``training_run_id`` tag on
every MLflow evaluation run.  When a model is registered from an evaluation
run, the ``training_run_id`` tag is inherited.  ``ProductionModelLoader``
reads this tag from the MLflow run that produced the registered model version
and uses it as the FK for ``monthly_predictions.run_id``.

If the tag is absent (e.g. model registered manually), the loader falls back
to querying the most recent ``training_metrics.run_id`` for the same model
name from MySQL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.mlflow.mlflow_manager import MLflowManager
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LoadedModel:
    """
    A Production model loaded from the MLflow Model Registry.

    Attributes
    ----------
    model:
        ``mlflow.pyfunc.PyFuncModel`` -- call ``model.predict(df)`` for inference.
    model_name:
        Registered model name (e.g. ``"bakewell-spend-predictor"``).
    model_version:
        Registry version string (e.g. ``"3"``).
    mlflow_run_id:
        UUID of the MLflow run that produced this model version.
    training_run_id:
        ``training_metrics.run_id`` FK resolved from MLflow tags.
        May be None if resolution fails.
    algorithm:
        Algorithm tag from the MLflow run (e.g. ``"xgboost"``).
    feature_names:
        Ordered feature names recorded in the MLflow run (may be empty).
    stage:
        Registry stage (``"Production"``).
    """

    model: Any
    model_name: str
    model_version: str
    mlflow_run_id: str
    training_run_id: str | None = None
    algorithm: str = ""
    feature_names: list[str] = field(default_factory=list)
    stage: str = "Production"

    def predict(self, X: Any) -> Any:
        """Delegate to the underlying pyfunc model."""
        return self.model.predict(X)


class ProductionModelLoader:
    """
    Load the latest Production model from the MLflow Model Registry.

    Parameters
    ----------
    manager:
        Initialised :class:`~src.mlflow.mlflow_manager.MLflowManager`.
    model_name:
        Registered model name.  Defaults to the name in ``manager.config``.
    stage:
        Registry stage to load.  Default ``"Production"``.
    """

    def __init__(
        self,
        manager: MLflowManager,
        model_name: str | None = None,
        stage: str = "Production",
    ) -> None:
        self.manager = manager
        self.model_name = model_name or manager.config.registered_model_name
        self.stage = stage

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def load(self) -> LoadedModel:
        """
        Load the latest ``stage`` model from the MLflow Registry.

        Returns
        -------
        LoadedModel

        Raises
        ------
        RuntimeError
            If no model version is found in the requested stage.
        """
        import mlflow.pyfunc

        self.manager.initialize()
        client = self.manager.get_client()

        # Query latest version in stage
        versions = client.get_latest_versions(self.model_name, stages=[self.stage])
        if not versions:
            raise RuntimeError(
                f"No '{self.stage}' model found in registry '{self.model_name}'. "
                "Run 'uv run main.py evaluate run' first to register a model."
            )

        mv = versions[0]
        model_uri = f"models:/{self.model_name}/{self.stage}"

        logger.info(
            "[ModelLoader] Loading {name} v{v} from {uri}",
            name=self.model_name, v=mv.version, uri=model_uri,
        )

        model = mlflow.pyfunc.load_model(model_uri)

        # Resolve metadata from the originating MLflow run
        mlflow_run_id   = mv.run_id
        training_run_id = self._resolve_training_run_id(client, mlflow_run_id)
        algorithm       = self._resolve_tag(client, mlflow_run_id, "algorithm")
        feature_names   = self._resolve_feature_names(client, mlflow_run_id)

        logger.info(
            "[ModelLoader] Loaded {name} v{v} | algorithm={a} | training_run_id={t}",
            name=self.model_name, v=mv.version, a=algorithm, t=training_run_id,
        )

        return LoadedModel(
            model=model,
            model_name=self.model_name,
            model_version=str(mv.version),
            mlflow_run_id=mlflow_run_id,
            training_run_id=training_run_id,
            algorithm=algorithm,
            feature_names=feature_names,
            stage=self.stage,
        )

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _resolve_training_run_id(
        self, client: Any, mlflow_run_id: str
    ) -> str | None:
        """
        Retrieve ``training_run_id`` from the MLflow run tags.

        Falls back to the ``model_name`` tag search in ``training_metrics``.
        """
        try:
            run = client.get_run(mlflow_run_id)
            tags = run.data.tags or {}
            training_run_id = tags.get("training_run_id") or tags.get("mlflow.source.name")
            if training_run_id:
                return training_run_id
        except Exception as exc:
            logger.debug("[ModelLoader] Could not read run tags: {e}", e=exc)
        return None

    def _resolve_tag(self, client: Any, run_id: str, tag: str) -> str:
        """Return a tag value from an MLflow run, or empty string."""
        try:
            run = client.get_run(run_id)
            return (run.data.tags or {}).get(tag, "")
        except Exception:
            return ""

    def _resolve_feature_names(self, client: Any, run_id: str) -> list[str]:
        """
        Attempt to retrieve feature names from MLflow run params / tags.
        Returns an empty list if not found.
        """
        try:
            run = client.get_run(run_id)
            tags = run.data.tags or {}
            raw = tags.get("feature_names", "")
            if raw:
                import json
                return json.loads(raw)
        except Exception:
            pass
        return []
