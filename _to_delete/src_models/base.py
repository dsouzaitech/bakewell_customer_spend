"""
src.models.base
===============
Abstract base class for all ML model wrappers in the platform.

Every concrete model (XGBoost, LightGBM, CatBoost, sklearn Pipeline, etc.)
must implement the :class:`BaseModel` interface.  This ensures:

- A consistent ``fit`` / ``predict`` / ``predict_proba`` API regardless of
  the underlying library.
- Standardised serialisation via :mod:`src.utils.io` (``save_model`` /
  ``load_model``).
- Mandatory model metadata (name, version, feature_names) for the model
  registry and experiment tracking.

Subclasses should call ``super().__init__()`` and pass ``name`` and
``version`` so the metadata is populated at construction time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.io import load_model, save_model
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ModelMetadata:
    """
    Structured metadata for a trained model artefact.

    Attributes
    ----------
    name:
        Human-readable model identifier (e.g. ``"xgboost_revenue_v1"``).
    version:
        Semantic version string.
    feature_names:
        Ordered list of feature column names the model was trained on.
    target:
        Name of the target variable.
    metrics:
        Dictionary of evaluation metrics produced during training.
    params:
        Hyperparameters used to train the model.
    """

    name: str
    version: str = "0.1.0"
    feature_names: list[str] = field(default_factory=list)
    target: str = "target"
    metrics: dict[str, float] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)


class BaseModel(ABC):
    """
    Abstract base class for all Bakewell ML model wrappers.

    Subclasses must implement :meth:`fit`, :meth:`predict`, and
    :meth:`get_feature_importance`.

    Parameters
    ----------
    name:
        Model name (stored in :attr:`metadata`).
    version:
        Model version string.
    """

    def __init__(self, name: str, version: str = "0.1.0") -> None:
        self.metadata = ModelMetadata(name=name, version=version)
        self._model: Any = None  # underlying library model instance
        self._is_fitted: bool = False

    # ── Abstract interface ────────────────────────────────────────────────────

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray | None = None,
        y_val: pd.Series | np.ndarray | None = None,
        **kwargs: Any,
    ) -> "BaseModel":
        """Train the model and return ``self`` for chaining."""
        ...

    @abstractmethod
    def predict(
        self, X: pd.DataFrame | np.ndarray, **kwargs: Any
    ) -> np.ndarray:
        """Return model predictions for ``X``."""
        ...

    @abstractmethod
    def get_feature_importance(self) -> pd.Series:
        """Return a Series of feature importances indexed by feature name."""
        ...

    # ── Optional override: predict_proba ─────────────────────────────────────

    def predict_proba(
        self, X: pd.DataFrame | np.ndarray, **kwargs: Any
    ) -> np.ndarray:
        """
        Return class probability estimates.

        Default implementation raises ``NotImplementedError`` — override in
        classification model subclasses.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support predict_proba."
        )

    # ── Serialisation helpers ─────────────────────────────────────────────────

    def save(self, path: Path | str) -> None:
        """
        Persist the model wrapper (including metadata) to disk.

        Parameters
        ----------
        path:
            Destination file path (conventionally ``.joblib``).
        """
        self._assert_fitted()
        save_model(self, path)
        logger.info(
            "Saved model: name={name} version={ver} path={path}",
            name=self.metadata.name,
            ver=self.metadata.version,
            path=path,
        )

    @classmethod
    def load(cls, path: Path | str) -> "BaseModel":
        """
        Load a previously saved model wrapper from disk.

        Parameters
        ----------
        path:
            Path to the ``.joblib`` file.

        Returns
        -------
        BaseModel
            The loaded model instance.
        """
        model: "BaseModel" = load_model(path)
        logger.info(
            "Loaded model: name={name} path={path}",
            name=model.metadata.name,
            path=path,
        )
        return model

    # ── Guard helpers ─────────────────────────────────────────────────────────

    def _assert_fitted(self) -> None:
        """Raise ``RuntimeError`` if the model has not been trained."""
        if not self._is_fitted:
            raise RuntimeError(
                f"{self.__class__.__name__} has not been fitted. Call .fit() first."
            )

    def __repr__(self) -> str:
        status = "fitted" if self._is_fitted else "unfitted"
        return (
            f"<{self.__class__.__name__}("
            f"name={self.metadata.name!r}, "
            f"version={self.metadata.version!r}, "
            f"status={status})>"
        )
