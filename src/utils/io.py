"""
src.utils.io
============
File I/O helpers for reading and writing data in multiple formats.

Supported formats
-----------------
- CSV  (via Pandas or Polars)
- Parquet (via PyArrow / Polars)
- JSON / JSONL
- Joblib (model serialisation)

All functions accept ``Path | str`` for file paths and log operations via
Loguru so that I/O activity is always visible in the application logs.

Design principles
-----------------
- Fail loudly with informative error messages rather than silently returning
  empty DataFrames.
- Never mutate the caller's DataFrame; always return a new object.
- Prefer Polars for large-file I/O (lazy evaluation, zero-copy) and Pandas
  for smaller analytical DataFrames that need richer index support.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import polars as pl

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# CSV helpers
# ──────────────────────────────────────────────────────────────────────────────


def read_csv_pandas(path: Path | str, **kwargs: Any) -> pd.DataFrame:
    """Read a CSV file into a Pandas DataFrame."""
    path = Path(path)
    logger.info("Reading CSV (pandas): {path}", path=path)
    return pd.read_csv(path, **kwargs)


def read_csv_polars(path: Path | str, **kwargs: Any) -> pl.DataFrame:
    """Read a CSV file into a Polars DataFrame."""
    path = Path(path)
    logger.info("Reading CSV (polars): {path}", path=path)
    return pl.read_csv(path, **kwargs)


def write_csv_pandas(df: pd.DataFrame, path: Path | str, **kwargs: Any) -> None:
    """Write a Pandas DataFrame to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, **kwargs)
    logger.info("Wrote CSV (pandas): {path} — {rows} rows", path=path, rows=len(df))


def write_csv_polars(df: pl.DataFrame, path: Path | str, **kwargs: Any) -> None:
    """Write a Polars DataFrame to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(path, **kwargs)
    logger.info("Wrote CSV (polars): {path} — {rows} rows", path=path, rows=len(df))


# ──────────────────────────────────────────────────────────────────────────────
# Parquet helpers
# ──────────────────────────────────────────────────────────────────────────────


def read_parquet_pandas(path: Path | str, **kwargs: Any) -> pd.DataFrame:
    """Read a Parquet file into a Pandas DataFrame via PyArrow."""
    path = Path(path)
    logger.info("Reading Parquet (pandas): {path}", path=path)
    return pd.read_parquet(path, engine="pyarrow", **kwargs)


def read_parquet_polars(path: Path | str, **kwargs: Any) -> pl.DataFrame:
    """Read a Parquet file into a Polars DataFrame."""
    path = Path(path)
    logger.info("Reading Parquet (polars): {path}", path=path)
    return pl.read_parquet(path, **kwargs)


def write_parquet_pandas(df: pd.DataFrame, path: Path | str, **kwargs: Any) -> None:
    """Write a Pandas DataFrame to Parquet via PyArrow."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", index=False, **kwargs)
    logger.info("Wrote Parquet (pandas): {path} — {rows} rows", path=path, rows=len(df))


def write_parquet_polars(df: pl.DataFrame, path: Path | str, **kwargs: Any) -> None:
    """Write a Polars DataFrame to Parquet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, **kwargs)
    logger.info("Wrote Parquet (polars): {path} — {rows} rows", path=path, rows=len(df))


# ──────────────────────────────────────────────────────────────────────────────
# JSON helpers
# ──────────────────────────────────────────────────────────────────────────────


def read_json(path: Path | str) -> Any:
    """Read a JSON file and return parsed Python object."""
    path = Path(path)
    logger.info("Reading JSON: {path}", path=path)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(data: Any, path: Path | str, indent: int = 2) -> None:
    """Write a Python object to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, default=str)
    logger.info("Wrote JSON: {path}", path=path)


# ──────────────────────────────────────────────────────────────────────────────
# Joblib (model serialisation)
# ──────────────────────────────────────────────────────────────────────────────


def save_model(obj: Any, path: Path | str, compress: int = 3) -> None:
    """
    Serialise a Python object (typically a scikit-learn pipeline or model)
    to disk using Joblib.

    Parameters
    ----------
    obj:
        The object to serialise.
    path:
        Destination file path (conventionally ``.joblib``).
    compress:
        Compression level 0–9 (0 = no compression, 9 = max).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=compress)
    logger.info("Saved model: {path}", path=path)


def load_model(path: Path | str) -> Any:
    """
    Load a Joblib-serialised object from disk.

    Parameters
    ----------
    path:
        Path to the ``.joblib`` file.

    Returns
    -------
    Any
        The deserialised Python object.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    logger.info("Loading model: {path}", path=path)
    return joblib.load(path)
