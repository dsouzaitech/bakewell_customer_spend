"""
src.pipelines.base
==================
Abstract base class for all end-to-end ML pipelines.

A pipeline encapsulates the full sequence of steps needed to go from raw data
to a trained, evaluated, and persisted model.  Concrete pipelines (e.g.
``RevenuePredictionPipeline``) subclass :class:`BasePipeline` and implement
:meth:`run`.

Design goals
------------
- Single :meth:`run` entry-point so pipelines can be triggered identically
  from the CLI, a scheduler, or a test.
- :class:`PipelineResult` captures enough context for experiment tracking
  without requiring an external MLflow / Weights & Biases dependency.
- Pipelines are stateless after construction — all state is carried in the
  :class:`PipelineResult` returned by :meth:`run`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    """
    Captures the outcome of a pipeline execution.

    Attributes
    ----------
    pipeline_name:
        Name of the pipeline that produced this result.
    run_id:
        Unique identifier for this run (ISO-8601 timestamp).
    success:
        ``True`` if the pipeline completed without errors.
    metrics:
        Dictionary of evaluation metrics produced during the run.
    artefacts:
        Mapping of artefact name → file path for any outputs saved to disk.
    params:
        Hyperparameters / config used for this run.
    error:
        Exception message if ``success`` is ``False``.
    duration_seconds:
        Wall-clock duration of the pipeline run.
    """

    pipeline_name: str
    run_id: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    success: bool = True
    metrics: dict[str, float] = field(default_factory=dict)
    artefacts: dict[str, str] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    duration_seconds: float = 0.0

    def summary(self) -> str:
        status = "SUCCESS" if self.success else "FAILED"
        return (
            f"[{status}] {self.pipeline_name} run_id={self.run_id} "
            f"duration={self.duration_seconds:.1f}s "
            f"metrics={self.metrics}"
        )


class BasePipeline(ABC):
    """
    Abstract base class for all Bakewell ML pipelines.

    Parameters
    ----------
    name:
        Human-readable pipeline name, used in logging and result metadata.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def run(self, **kwargs: Any) -> PipelineResult:
        """
        Execute the full pipeline.

        Subclasses must implement this method.  It should:

        1. Load / query the data.
        2. Run feature engineering.
        3. Train and evaluate the model.
        4. Persist artefacts.
        5. Return a populated :class:`PipelineResult`.

        Parameters
        ----------
        **kwargs:
            Pipeline-specific runtime parameters (e.g. date ranges,
            model hyperparameter overrides).

        Returns
        -------
        PipelineResult
            Execution summary including metrics and artefact paths.
        """
        ...

    def _timed_run(self, **kwargs: Any) -> PipelineResult:
        """
        Wrapper that times :meth:`run` and catches top-level exceptions.

        Calling :meth:`_timed_run` instead of :meth:`run` directly gives
        you a populated ``duration_seconds`` and catches unhandled exceptions
        into ``PipelineResult.error`` rather than propagating them.
        """
        import time

        logger.info("Starting pipeline: {name}", name=self.name)
        start = time.perf_counter()
        try:
            result = self.run(**kwargs)
        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - start
            logger.exception("Pipeline {name} failed: {err}", name=self.name, err=exc)
            result = PipelineResult(
                pipeline_name=self.name,
                success=False,
                error=str(exc),
                duration_seconds=elapsed,
            )
        else:
            result.duration_seconds = time.perf_counter() - start

        logger.info(result.summary())
        return result
