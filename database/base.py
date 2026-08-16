"""
database.base
=============
Declarative base for all SQLAlchemy ORM models.

Every ORM model in this project must inherit from :class:`Base`.  Alembic's
``env.py`` imports ``Base.metadata`` to auto-detect schema changes and generate
migration scripts.

Design notes
------------
- ``DeclarativeBase`` is the SQLAlchemy 2.x API (replaces the older
  ``declarative_base()`` factory function).
- ``TimestampMixin`` provides ``created_at`` / ``updated_at`` audit columns
  that are automatically populated by the database server, avoiding any
  application-clock skew.
- ``ReprMixin`` gives every model a readable ``__repr__`` for debugging.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, func
from sqlalchemy.orm import DeclarativeBase, Mapped, MappedColumn, mapped_column


# ──────────────────────────────────────────────────────────────────────────────
# Mixins
# ──────────────────────────────────────────────────────────────────────────────


class TimestampMixin:
    """Adds server-side ``created_at`` and ``updated_at`` audit columns."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        doc="Row creation timestamp (set by the database server).",
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
        doc="Row last-update timestamp (auto-updated by the database server).",
    )


class ReprMixin:
    """Provides a generic ``__repr__`` showing table name and primary key(s)."""

    def __repr__(self) -> str:
        mapper = self.__class__.__mapper__  # type: ignore[attr-defined]
        pk_values = {
            col.key: getattr(self, col.key)
            for col in mapper.primary_key
        }
        pairs = ", ".join(f"{k}={v!r}" for k, v in pk_values.items())
        return f"<{self.__class__.__name__}({pairs})>"


# ──────────────────────────────────────────────────────────────────────────────
# Declarative Base
# ──────────────────────────────────────────────────────────────────────────────


class Base(DeclarativeBase):
    """
    Project-wide SQLAlchemy declarative base.

    All ORM models inherit from this class.  The ``metadata`` attribute is used
    by Alembic to inspect the current schema and generate migration scripts.
    """
