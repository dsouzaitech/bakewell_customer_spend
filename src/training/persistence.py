"""
src.training.persistence
=========================
Model serialisation and deserialisation utilities.

These are standalone functions (not methods on a class) so that:
1. :class:`~src.training.metrics.MetricsStore` can delegate to them.
2. Phase 6 MLflow artifact logging can call them from outside the training
   pipeline without touching MetricsStore.
3. Any future serving layer can load models without importing the full
   training stack.

Functions
---------
model_path(model_dir, run_id) -> Path
    Canonical path for a model artefact given a run_id.
save_model(model, path, compress) -> Path
    Serialise a fitted estimator with joblib.
load_model(path) -> Any
    Deserialise a previously saved estimator.
load_model_by_run_id(model_dir, run_id) -> Any
    Convenience wrapper: resolve path then load.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Default joblib compression level (0=none, 9=max; 3 balances size vs speed)
DEFAULT_COMPRESS: int = 3


def model_path(model_dir: str | Path, run_id: str) -> Path:
    """
    Return the canonical joblib path for a model artefact.

    The ``run_id`` is sanitised (colons and spaces replaced) to ensure the
    path is valid on all operating systems.

    Parameters
    ----------
    model_dir:
        Root directory for model artefacts (e.g. ``"models"``).
    run_id:
        Unique run identifier (e.g. ``"20240615T143201_XGBoost"``).

    Returns
    -------
    Path
        ``<model_dir>/<safe_run_id>.joblib``
    """
    safe_name = run_id.replace(":", "-").replace(" ", "_")
    return Path(model_dir) / f"{safe_name}.joblib"


def save_model(
    model: Any,
    path: Path | str,
    compress: int = DEFAULT_COMPRESS,
) -> Path:
    """
    Serialise a fitted estimator to a joblib file.

    Creates parent directories if they do not exist.

    Parameters
    ----------
    model:
        Any scikit-learn compatible fitted estimator.
    path:
        Destination path.  Should be the value returned by :func:`model_path`.
    compress:
        joblib compression level, 0-9.  Default 3.

    Returns
    -------
    Path
        Absolute resolved path to the saved artefact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=compress)
    size_kb = path.stat().st_size / 1024
    logger.info(
        "[persistence] Saved model -> {p} ({s:.1f} KB, compress={c})",
        p=path, s=size_kb, c=compress,
    )
    return path.resolve()


def load_model(path: Path | str) -> Any:
    """
    Deserialise a joblib model artefact.

    Parameters
    ----------
    path:
        Path to a ``.joblib`` file.

    Returns
    -------
    Any
        The deserialised estimator.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model artefact not found: {path}")
    model = joblib.load(path)
    logger.info("[persistence] Loaded model from {p}", p=path)
    return model


def load_model_by_run_id(model_dir: str | Path, run_id: str) -> Any:
    """
    Convenience function: resolve the path from ``model_dir`` + ``run_id``
    and load the model.

    Parameters
    ----------
    model_dir:
        Root directory for model artefacts.
    run_id:
        Unique run identifier.

    Returns
    -------
    Any
        The deserialised estimator.
    """
    path = model_path(model_dir, run_id)
    return load_model(path)
