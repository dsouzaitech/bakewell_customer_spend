"""
database
========
Top-level ORM package.

Exports the declarative Base, SessionLocal factory, and all ORM model classes
so that Alembic and application code share a single import surface.

Usage
-----
    from database import Base, SessionLocal, engine
    from database.models import Customer, Transaction
"""

from database.base import Base
from database.database import engine
from database.models import Customer, Transaction
from database.session import SessionLocal, get_db

__all__ = [
    "Base",
    "Customer",
    "SessionLocal",
    "Transaction",
    "engine",
    "get_db",
]
