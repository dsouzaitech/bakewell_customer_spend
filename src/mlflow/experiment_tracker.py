"""
src.mlflow.experiment_tracker
==============================
Experiment tracking -- Phase 6 ACTIVATED.

Wraps ``mlflow.start_run()`` in a context manager that:
1. Opens a parent run (one per model tuning study or training session).
2. Opens child runs inside the parent (one per Optuna trial).
3. Provides ``log_params``, ``log_metrics``, and ``set_tags`` that delegate
   directly to the MLflow SDK.

Usage::

    manager = MLflowManager(config)
    manager.initialize()
    tracker = ExperimentTracker(manager)

    # Training run
    with tracker.start_run("XGBoost_20240615T143201") as run_ctx:
        tracker.log_params({"n_estimators": 1000})
        tracker.log_metrics({"cv_rmse": 0.234, "test_r2": 0.91})

    # Nested tuning run (parent then child)
    with tracker.start_run("XGBoost_tuning_20240615", tags={"phase": "tuning"}) as parent:
        for trial in study.trials:
            with tracker.start_run(f"XGBoost_trial_{trial.number}", nested=True) as child:
                tracker.log_params(trial.params)
                tracker.log_metrics({"cv_rmse": trial.value})
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator

from src.mlflow.mlflow_manager import MLflowManager
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RunContext:
    """
    Metadata for an active MLflow run.

    Populated by :meth:`ExperimentTracker.start_run`.
    """

    run_name: str
    experiment_name: str
    tags: dict[str, str] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    mlflow_run_id: str | None = None
    artifact_uri: str | None = None
    status: str = "RUNNING"


class ExperimentTracker:
    """
    Context-manager wrapper around ``mlflow.start_run``.

    Parameters
    ----------
    manager:
        Initialised :class:`~src.mlflow.mlflow_manager.MLflowManager`.
    """

    def __init__(self, manager: MLflowManager) -> None:
        self.manager = manager
        self._active_run: RunContext | None = None

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    @contextmanager
    def start_run(
        self,
        run_name: str,
        tags: dict[str, str] | None = None,
        nested: bool = False,
    ) -> Generator[RunContext, None, None]:
        """
        Context manager wrapping ``mlflow.start_run()``.

        Parameters
        ----------
        run_name:
            Human-readable run identifier.
        tags:
            Arbitrary key-value metadata attached to the run.
        nested:
            If True, starts a child run inside the currently active parent run.
            Required for Optuna trial runs nested under a study parent run.

        Yields
        ------
        RunContext
            Populated with the MLflow run ID and artifact URI.
        """
        if not self.manager.is_enabled():
            run_ctx = RunContext(
                run_name=run_name,
                experiment_name=self.manager.config.experiment_name,
                tags=tags or {},
            )
            yield run_ctx
            return

        import mlflow

        run_ctx = RunContext(
            run_name=run_name,
            experiment_name=self.manager.config.experiment_name,
            tags=tags or {},
        )
        prev_run = self._active_run
        self._active_run = run_ctx

        try:
            with mlflow.start_run(run_name=run_name, tags=tags or {}, nested=nested) as active:
                run_ctx.mlflow_run_id = active.info.run_id
                run_ctx.artifact_uri = active.info.artifact_uri
                logger.debug(
                    "[ExperimentTracker] start_run({n}, id={i}, nested={ne})",
                    n=run_name, i=active.info.run_id, ne=nested,
                )
                yield run_ctx
                run_ctx.status = "FINISHED"
        except Exception:
            run_ctx.status = "FAILED"
            raise
        finally:
            self._active_run = prev_run

    def log_params(self, params: dict[str, Any]) -> None:
        """Log a dict of hyperparameters to the active MLflow run."""
        import mlflow
        if not self.manager.is_enabled():
            return
        if self._active_run is not None:
            self._active_run.params.update(params)
        # MLflow log_params only accepts str values; coerce everything
        safe = {k: str(v) for k, v in params.items()}
        mlflow.log_params(safe)

    def log_metrics(
        self,
        metrics: dict[str, float],
        step: int | None = None,
    ) -> None:
        """Log a dict of scalar metrics to the active MLflow run."""
        import mlflow
        if not self.manager.is_enabled():
            return
        if self._active_run is not None:
            self._active_run.metrics.update(metrics)
        mlflow.log_metrics(metrics, step=step)

    def set_tags(self, tags: dict[str, str]) -> None:
        """Attach key-value tags to the active run."""
        import mlflow
        if not self.manager.is_enabled():
            return
        if self._active_run is not None:
            self._active_run.tags.update(tags)
        mlflow.set_tags(tags)

    @property
    def active_run(self) -> RunContext | None:
        return self._active_run
