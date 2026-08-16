"""
src.utils.config
================
Hydra configuration helpers for programmatic (non-CLI) usage.

Hydra is primarily designed for CLI entry-points decorated with
``@hydra.main``.  This module provides :func:`load_config` for loading the
composed config tree from within scripts, notebooks, and tests — without
having to be inside a Hydra-managed process.

Usage
-----
    from src.utils.config import load_config

    cfg = load_config()
    print(cfg.database.host)       # → "localhost"
    print(cfg.app.api.port)        # → 8000
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf


# Default config directory relative to the project root.
_DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def load_config(
    config_dir: Path | str | None = None,
    config_name: str = "config",
    overrides: list[str] | None = None,
) -> DictConfig:
    """
    Load and compose the Hydra configuration tree.

    Parameters
    ----------
    config_dir:
        Absolute path to the Hydra config directory.  Defaults to the
        project-level ``config/`` directory.
    config_name:
        Root config file name (without ``.yaml`` extension).
    overrides:
        Optional list of Hydra override strings, e.g.
        ``["database.pool_size=20", "app.debug=true"]``.

    Returns
    -------
    DictConfig
        The fully composed OmegaConf configuration tree.

    Examples
    --------
    >>> cfg = load_config(overrides=["app.api.port=9000"])
    >>> cfg.app.api.port
    9000
    """
    cfg_dir = Path(config_dir) if config_dir else _DEFAULT_CONFIG_DIR

    # Clear any previous Hydra state (important for repeated calls in tests).
    GlobalHydra.instance().clear()

    with initialize_config_dir(config_dir=str(cfg_dir), version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides or [])

    return cfg


def cfg_to_dict(cfg: DictConfig) -> dict[str, Any]:
    """
    Convert an OmegaConf DictConfig to a plain Python dict.

    Useful for serialising config to JSON or passing to libraries that do not
    understand OmegaConf objects.

    Parameters
    ----------
    cfg:
        OmegaConf configuration node.

    Returns
    -------
    dict
        Resolved, plain-Python representation of the config.
    """
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)  # type: ignore[return-value]
