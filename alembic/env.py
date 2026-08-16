"""
alembic/env.py
==============
Alembic migration runtime environment.

This module is executed by every ``alembic`` CLI command.  It wires up:

1. The SQLAlchemy engine (read from environment variables via
   ``database.database.engine``).
2. The declarative metadata (``database.base.Base.metadata``) so Alembic
   can auto-detect schema differences between the ORM models and the live DB.

Both **online** (real DB connection) and **offline** (SQL script generation)
migration modes are supported.
"""

from __future__ import annotations

import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

# ── Ensure the project root is on sys.path so local packages resolve ──────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Load .env so engine picks up credentials ──────────────────────────────────
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

# ── Import ORM metadata and engine URL ────────────────────────────────────────
from database.base import Base  # noqa: E402
from database.database import get_settings  # noqa: E402

# ──────────────────────────────────────────────────────────────────────────────
# Alembic Config object (gives access to alembic.ini values)
# ──────────────────────────────────────────────────────────────────────────────
config = context.config

# Set the SQLAlchemy URL from our settings so alembic.ini doesn't need
# hardcoded credentials.
settings = get_settings()
config.set_main_option("sqlalchemy.url", settings.url)

# Configure Python logging from the alembic.ini [loggers] section.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# ── Target metadata for --autogenerate support ────────────────────────────────
target_metadata = Base.metadata


# ──────────────────────────────────────────────────────────────────────────────
# Offline mode — generate SQL without a live DB connection
# ──────────────────────────────────────────────────────────────────────────────


def run_migrations_offline() -> None:
    """
    Run migrations in 'offline' mode.

    Generates a SQL script rather than executing against a live database.
    Useful for review, auditing, or applying migrations on a DB you cannot
    connect to directly.
    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,           # detect column type changes
        compare_server_default=True,  # detect server_default changes
    )

    with context.begin_transaction():
        context.run_migrations()


# ──────────────────────────────────────────────────────────────────────────────
# Online mode — execute against a live DB connection
# ──────────────────────────────────────────────────────────────────────────────


def run_migrations_online() -> None:
    """
    Run migrations in 'online' mode against a live database connection.

    Uses ``NullPool`` so that Alembic commands do not hold idle connections
    open after the migration completes.
    """
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
        )

        with context.begin_transaction():
            context.run_migrations()


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
