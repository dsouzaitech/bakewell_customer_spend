"""
src.data.loader
===============
Data loading abstractions for reading raw and processed datasets.

This module provides a unified interface for loading data from multiple
sources (file system, database) into Pandas or Polars DataFrames.  All
loaders are thin wrappers around :mod:`src.utils.io` that add:

- Path resolution relative to configured data directories.
- Schema validation stubs (to be wired up with Pydantic in later iterations).
- Structured logging of every load operation.

Design note
-----------
Loaders intentionally do *not* do any transformation — that responsibility
belongs to :mod:`src.features.engineering`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
import polars as pl

from src.utils.io import (
    read_csv_pandas,
    read_csv_polars,
    read_parquet_pandas,
    read_parquet_polars,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

# ── Type aliases ──────────────────────────────────────────────────────────────
DataFormat = Literal["csv", "parquet"]
EngineType = Literal["pandas", "polars"]


class DataLoader:
    """
    Unified data loader for the Bakewell platform.

    Parameters
    ----------
    base_dir:
        Root directory under which raw / processed / synthetic subdirectories
        live.  Typically set from ``cfg.paths.data_raw`` etc.
    """

    def __init__(self, base_dir: Path | str = "data") -> None:
        self.base_dir = Path(base_dir)

    # ── Public API ────────────────────────────────────────────────────────────

    def load(
        self,
        filename: str,
        subdir: Literal["raw", "processed", "synthetic"] = "raw",
        fmt: DataFormat = "parquet",
        engine: EngineType = "polars",
        **kwargs: object,
    ) -> pd.DataFrame | pl.DataFrame:
        """
        Load a dataset file from the configured data directory.

        Parameters
        ----------
        filename:
            File name (with extension) relative to ``base_dir / subdir``.
        subdir:
            Sub-directory to read from: ``raw``, ``processed``, or
            ``synthetic``.
        fmt:
            File format: ``csv`` or ``parquet``.
        engine:
            DataFrame library to use: ``pandas`` or ``polars``.
        **kwargs:
            Passed through to the underlying reader function.

        Returns
        -------
        pd.DataFrame | pl.DataFrame
            The loaded dataset.
        """
        path = self.base_dir / subdir / filename
        logger.info(
            "Loading dataset: path={path} fmt={fmt} engine={engine}",
            path=path,
            fmt=fmt,
            engine=engine,
        )

        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        if fmt == "csv" and engine == "pandas":
            return read_csv_pandas(path, **kwargs)
        if fmt == "csv" and engine == "polars":
            return read_csv_polars(path, **kwargs)
        if fmt == "parquet" and engine == "pandas":
            return read_parquet_pandas(path, **kwargs)
        if fmt == "parquet" and engine == "polars":
            return read_parquet_polars(path, **kwargs)

        raise ValueError(f"Unsupported combination: fmt={fmt!r}, engine={engine!r}")

    def list_files(
        self,
        subdir: Literal["raw", "processed", "synthetic"] = "raw",
        pattern: str = "*",
    ) -> list[Path]:
        """
        List files in a data subdirectory matching a glob pattern.

        Parameters
        ----------
        subdir:
            Subdirectory to scan.
        pattern:
            Glob pattern (default ``*`` returns all files).

        Returns
        -------
        list[Path]
            Sorted list of matching file paths.
        """
        directory = self.base_dir / subdir
        if not directory.exists():
            logger.warning("Data directory does not exist: {d}", d=directory)
            return []
        return sorted(directory.glob(pattern))
