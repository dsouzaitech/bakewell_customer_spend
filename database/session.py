"""
database.session
================
SQLAlchemy session factory and FastAPI dependency.

The ``SessionLocal`` factory creates database sessions that are:
- Bound to the shared application engine.
- Not auto-committed or auto-flushed — giving full transactional control.
- Thread-safe (each call to ``SessionLocal()`` creates an independent session).

:func:`get_db` is a FastAPI dependency that yields a session per HTTP request
and guarantees the session is always closed — even on exceptions.

Usage (FastAPI route)
---------------------
    from fastapi import Depends
    from sqlalchemy.orm import Session
    from database.session import get_db

    @router.get("/customers")
    def list_customers(db: Session = Depends(get_db)):
        ...
"""

from __future__ import annotations

from collections.abc import Generator

from loguru import logger
from sqlalchemy.orm import Session, sessionmaker

from database.database import engine

# ──────────────────────────────────────────────────────────────────────────────
# Session factory
# ──────────────────────────────────────────────────────────────────────────────

SessionLocal: sessionmaker[Session] = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,  # keep objects usable after commit (avoids lazy-load issues)
)
"""
Application-wide session factory.

Call ``SessionLocal()`` to obtain a new :class:`~sqlalchemy.orm.Session`.
Always close sessions explicitly or use the :func:`get_db` context helper.
"""


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI / context-manager dependency
# ──────────────────────────────────────────────────────────────────────────────


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency that provides a per-request database session.

    Yields a :class:`~sqlalchemy.orm.Session` and ensures it is closed in
    the finally block, regardless of whether an exception occurred.

    Example
    -------
    ::

        @router.post("/customers")
        def create_customer(payload: CustomerCreate, db: Session = Depends(get_db)):
            customer = Customer(**payload.model_dump())
            db.add(customer)
            db.commit()
            db.refresh(customer)
            return customer
    """
    db: Session = SessionLocal()
    try:
        yield db
    except Exception:
        logger.exception("Database session error — rolling back transaction.")
        db.rollback()
        raise
    finally:
        db.close()
