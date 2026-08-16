"""
src.utils.logging
=================
Centralised Loguru configuration for the Bakewell platform.

Responsibilities
----------------
- Remove Loguru's default stderr handler.
- Configure console, rotating file, and error-file sinks from the Hydra
  logging config (or sane defaults if called outside a Hydra context).
- Provide :func:`get_logger` as the single import point for all module-level
  loggers throughout the codebase.

Usage
-----
    from src.utils.logging import configure_logging, get_logger

    configure_logging()          # call once at application start-up
    logger = get_logger(__name__)
    logger.info("Service started.")
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from loguru import logger


# ──────────────────────────────────────────────────────────────────────────────
# Public helpers
# ──────────────────────────────────────────────────────────────────────────────


def get_logger(name: str = "bakewell") -> "logger":  # type: ignore[valid-type]
    """
    Return the Loguru logger, pre-bound with the calling module's name.

    Parameters
    ----------
    name:
        Typically ``__name__`` of the calling module.

    Returns
    -------
    loguru.Logger
        A context-bound logger instance.
    """
    return logger.bind(module=name)


def configure_logging(
    level: str = "INFO",
    log_dir: str | Path = "logs",
    colorize: bool = True,
    serialize_file: bool = False,
) -> None:
    """
    Configure Loguru sinks for the application.

    This function is idempotent — it removes all existing handlers before
    adding the new ones, so it is safe to call multiple times (e.g., in tests
    with different log levels).

    Parameters
    ----------
    level:
        Minimum log level for the console and file sinks.
    log_dir:
        Directory in which rotating log files will be written.
    colorize:
        Whether to colourize the console sink output.
    serialize_file:
        If ``True``, the file sink emits JSON-lines instead of plain text.
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # Clear all existing handlers (important for test isolation).
    logger.remove()

    # ── Console sink ──────────────────────────────────────────────────────────
    console_fmt = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{extra[module]}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan>"
        " — <level>{message}</level>"
    )
    logger.add(
        sys.stdout,
        format=console_fmt,
        level=level,
        colorize=colorize,
        enqueue=False,
    )

    # ── Rotating file sink ────────────────────────────────────────────────────
    file_fmt = (
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
        "{level: <8} | "
        "{extra[module]}:{function}:{line} — {message}"
    )
    logger.add(
        log_path / "bakewell_{time:YYYY-MM-DD}.log",
        format=file_fmt,
        level=level,
        rotation="500 MB",
        retention="14 days",
        compression="gz",
        serialize=serialize_file,
        enqueue=True,
    )

    # ── Error-only sink ───────────────────────────────────────────────────────
    logger.add(
        log_path / "bakewell_errors_{time:YYYY-MM-DD}.log",
        level="ERROR",
        rotation="100 MB",
        retention="30 days",
        compression="gz",
        serialize=True,   # always JSON for error sinks
        enqueue=True,
    )

    logger.bind(module=__name__).info(
        "Logging configured: level={level} log_dir={log_dir}",
        level=level,
        log_dir=str(log_path.resolve()),
    )


def configure_logging_from_hydra(cfg: Any) -> None:
    """
    Configure Loguru from a Hydra ``logging`` config node.

    Parameters
    ----------
    cfg:
        The ``cfg.logging`` OmegaConf DictConfig node from a Hydra app.
    """
    configure_logging(
        level=cfg.level,
        log_dir=Path("logs"),
        colorize=cfg.sinks.console.colorize,
        serialize_file=cfg.sinks.file.get("serialize", False),
    )
