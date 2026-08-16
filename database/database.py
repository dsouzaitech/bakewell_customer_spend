"""
database.database
=================
SQLAlchemy engine factory.

Responsibilities
----------------
- Reads all connection parameters from environment variables (via
  ``pydantic-settings``), building a validated :class:`DatabaseSettings`
  dataclass.
- Constructs a single ``engine`` instance that is shared across the entire
  application lifetime (module-level singleton pattern).
- Exposes :func:`create_tables` for first-time schema creation (useful in
  tests and local dev) and :func:`ping_database` for health-check probes.

Environment variables (see .env.example)
----------------------------------------
DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD,
DB_POOL_SIZE, DB_MAX_OVERFLOW, DB_POOL_TIMEOUT, DB_POOL_RECYCLE, DB_ECHO_SQL
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv
from loguru import logger
from sqlalchemy import Engine, create_engine, text

# Load .env early so os.getenv picks up values at import time.
load_dotenv()


# ──────────────────────────────────────────────────────────────────────────────
# Settings dataclass
# ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class DatabaseSettings:
    """
    Validated database connection settings loaded from environment variables.

    Using a frozen dataclass ensures settings are immutable after construction,
    preventing accidental mutation in long-running processes.
    """

    host: str = field(default_factory=lambda: os.getenv("DB_HOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.getenv("DB_PORT", "3306")))
    name: str = field(default_factory=lambda: os.getenv("DB_NAME", "bakewell_spend"))
    user: str = field(default_factory=lambda: os.getenv("DB_USER", "root"))
    password: str = field(default_factory=lambda: os.getenv("DB_PASSWORD", ""))
    pool_size: int = field(default_factory=lambda: int(os.getenv("DB_POOL_SIZE", "10")))
    max_overflow: int = field(default_factory=lambda: int(os.getenv("DB_MAX_OVERFLOW", "20")))
    pool_timeout: int = field(default_factory=lambda: int(os.getenv("DB_POOL_TIMEOUT", "30")))
    pool_recycle: int = field(default_factory=lambda: int(os.getenv("DB_POOL_RECYCLE", "1800")))
    echo_sql: bool = field(
        default_factory=lambda: os.getenv("DB_ECHO_SQL", "false").lower() == "true"
    )

    @property
    def url(self) -> str:
        """
        Return a SQLAlchemy-compatible connection URL.

        Uses the ``mysql+pymysql`` dialect.  PyMySQL is a pure-Python MySQL
        client that works without a native C extension, making it portable
        across all deployment environments.
        """
        return (
            f"mysql+pymysql://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.name}"
            f"?charset=utf8mb4"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Engine factory
# ──────────────────────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_settings() -> DatabaseSettings:
    """
    Return the singleton :class:`DatabaseSettings` instance.

    ``@lru_cache`` guarantees the environment is read exactly once per process,
    even if ``get_settings()`` is called from multiple modules.
    """
    return DatabaseSettings()


def build_engine(settings: DatabaseSettings | None = None) -> Engine:
    """
    Create and return a configured SQLAlchemy :class:`Engine`.

    Parameters
    ----------
    settings:
        Optional settings override.  If ``None``, uses :func:`get_settings`.

    Returns
    -------
    Engine
        A connection-pooled engine ready for use.
    """
    cfg = settings or get_settings()

    logger.info(
        "Creating SQLAlchemy engine: host={host} db={db} pool_size={pool}",
        host=cfg.host,
        db=cfg.name,
        pool=cfg.pool_size,
    )

    return create_engine(
        cfg.url,
        pool_size=cfg.pool_size,
        max_overflow=cfg.max_overflow,
        pool_timeout=cfg.pool_timeout,
        pool_recycle=cfg.pool_recycle,
        pool_pre_ping=True,   # validate connections before use (handles stale connections)
        echo=cfg.echo_sql,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Module-level singleton engine
# ──────────────────────────────────────────────────────────────────────────────

#: The shared application engine.  Import this directly where needed.
engine: Engine = build_engine()


# ──────────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────────


def create_tables() -> None:
    """
    Create all tables defined on ``Base.metadata`` (idempotent).

    Intended for local development and test fixtures only.
    In production, always use Alembic migrations (``make db-upgrade``).
    """
    from database.base import Base  # local import avoids circular dependency

    logger.info("Creating all database tables (if not exist)…")
    Base.metadata.create_all(bind=engine)
    logger.success("Tables created.")


def drop_tables() -> None:
    """
    Drop all tables defined on ``Base.metadata``.

    **Destructive** — only for use in test teardown or local dev resets.
    """
    from database.base import Base

    logger.warning("Dropping all database tables — this is destructive!")
    Base.metadata.drop_all(bind=engine)
    logger.warning("All tables dropped.")


def ping_database() -> bool:
    """
    Execute a lightweight ``SELECT 1`` to verify the DB connection is alive.

    Returns
    -------
    bool
        ``True`` if the connection is healthy, ``False`` otherwise.
    """
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.debug("Database ping: OK")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.error("Database ping failed: {err}", err=exc)
        return False
