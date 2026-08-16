"""
src.eda.base
============
Shared types and helpers used by every EDA analysis module.

:class:`EDAResult`
    Standardised return type carrying the module name, status, all generated
    figure paths, metric data, and any warnings raised during analysis.

:func:`guard_empty`
    Decorator that short-circuits an analysis function when the DataFrame it
    receives has no rows, writing an empty-figure placeholder instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.logging import get_logger
from src.visualization.utils import empty_figure, save_figure

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# EDA Result container
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class EDAResult:
    """
    Standardised output for every EDA analysis module.

    Attributes
    ----------
    module:
        Short module identifier, e.g. ``"missing_values"``.
    figures:
        List of file paths for every saved figure (HTML and/or PNG).
    metrics:
        Dictionary of scalar metrics computed during the analysis.
    dataframes:
        Named DataFrames produced (e.g. the raw report table).
    warnings:
        Non-fatal issues encountered during analysis.
    error:
        Set if the module raised an unhandled exception.
    """

    module: str
    figures: list[Path] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    dataframes: dict[str, pd.DataFrame] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None

    def save_metrics_json(self, path: Path | str) -> Path:
        """
        Persist ``self.metrics`` as a JSON file.

        Parameters
        ----------
        path:
            Destination file path.

        Returns
        -------
        Path
            The written file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Convert any non-serialisable types (numpy, pandas, Path) to plain Python.
        import numpy as np

        def _convert(obj: Any) -> Any:
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, pd.Series):
                return obj.tolist()
            if isinstance(obj, Path):
                return str(obj)
            return str(obj)

        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.metrics, fh, indent=2, default=_convert)
        logger.debug("Saved metrics JSON: {p}", p=path)
        return path

    def save_dataframe_csv(self, name: str, path: Path | str) -> Path | None:
        """
        Persist a named DataFrame from ``self.dataframes`` as CSV.

        Returns ``None`` if the DataFrame does not exist.
        """
        df = self.dataframes.get(name)
        if df is None or df.empty:
            return None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.debug("Saved DataFrame CSV: {p}", p=path)
        return path


# ──────────────────────────────────────────────────────────────────────────────
# Empty-data guard
# ──────────────────────────────────────────────────────────────────────────────


def handle_empty(
    result: EDAResult,
    fig_path: Path,
    message: str = "No data available in the database for this analysis.",
) -> EDAResult:
    """
    Save an empty-data placeholder figure and attach a warning to ``result``.

    Called by individual modules when a query returns zero rows.
    """
    fig = empty_figure(message)
    paths = save_figure(fig, fig_path)
    result.figures.extend(paths)
    result.warnings.append(message)
    logger.warning("[{mod}] {msg}", mod=result.module, msg=message)
    return result
