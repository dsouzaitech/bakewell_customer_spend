"""
src.database.connection
========================
SQLAlchemy engine factory for Hydra-managed call sites.

The CLI commands (``tune``, ``evaluate``, ``predict``, ``dashboard``) and the
FastAPI application build their database engine from a composed Hydra config
tree (``cfg.database``, sourced from ``config/database.yaml``) rather than
reading environment variables directly. :func:`create_engine_from_config`
converts that config node into a pooled SQLAlchemy :class:`~sqlalchemy.Engine`,
using the same connection-pool defaults as :func:`database.database.build_engine`.

See ``PROJECT_RULES.md`` §2 ("Connection pooling — do not bypass"): always
obtain the engine through this function rather than constructing a throwaway
engine per request.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine, create_engine

from src.utils.logging import get_logger

logger = get_logger(__name__)


def create_engine_from_config(cfg: Any) -> Engine:
    """
    Build a pooled SQLAlchemy Engine from a Hydra ``database`` config node.

    Parameters
    ----------
    cfg:
        The ``cfg.database`` OmegaConf node composed from
        ``config/database.yaml`` (already resolved from environment
        variables via ``${oc.env:...}`` interpolation).

    Returns
    -------
    Engine
        A connection-pooled engine using the ``mysql+pymysql`` dialect.
    """
    host = cfg.host
    port = int(cfg.port)
    name = cfg.name
    user = cfg.user
    password = cfg.password
    pool_size = int(cfg.pool_size)
    max_overflow = int(cfg.max_overflow)
    pool_timeout = int(cfg.pool_timeout)
    pool_recycle = int(cfg.pool_recycle)
    echo_sql = bool(cfg.echo_sql)

    url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{name}?charset=utf8mb4"

    logger.info(
        "Creating SQLAlchemy engine from Hydra config: host={host} db={db} pool_size={pool}",
        host=host,
        db=name,
        pool=pool_size,
    )

    return create_engine(
        url,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=pool_timeout,
        pool_recycle=pool_recycle,
        pool_pre_ping=True,  # validate connections before use (handles stale connections)
        echo=echo_sql,
    )
