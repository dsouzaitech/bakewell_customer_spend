"""
tests/conftest.py
=================
Pytest fixtures shared across the entire test suite.

Fixtures
--------
engine          In-memory SQLite engine for fast, isolated DB tests.
db_session      SQLAlchemy session bound to the in-memory engine; rolled
                back after each test so tests don't pollute each other.
client          FastAPI test client (uses ``db_session`` via DI override).
sample_df       A small Pandas DataFrame for unit-testing data utilities.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import date

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from database.base import Base
from database.session import get_db
from src.api.main import app


# ──────────────────────────────────────────────────────────────────────────────
# In-memory SQLite engine (no MySQL required for unit tests)
# ──────────────────────────────────────────────────────────────────────────────

# Note: SQLite does not support all MySQL DDL features (e.g. BIGINT FK cascade
# semantics differ slightly), but it is sufficient for ORM-level unit tests.


@pytest.fixture(scope="session")
def engine():
    """Session-scoped in-memory SQLite engine with all ORM tables created."""
    _engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=_engine)
    yield _engine
    _engine.dispose()


@pytest.fixture(scope="function")
def db_session(engine) -> Generator[Session, None, None]:
    """
    Function-scoped database session.

    Each test runs inside a SAVEPOINT that is rolled back on teardown,
    ensuring test isolation without re-creating the schema for every test.
    """
    connection = engine.connect()
    transaction = connection.begin()
    TestingSessionLocal = sessionmaker(
        bind=connection, autocommit=False, autoflush=False, expire_on_commit=False
    )
    session = TestingSessionLocal()

    yield session

    session.close()
    transaction.rollback()
    connection.close()


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI test client
# ──────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="function")
def client(db_session: Session) -> Generator[TestClient, None, None]:
    """
    FastAPI test client with the ``get_db`` dependency overridden to use the
    in-memory SQLite session.
    """

    def _override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


# ──────────────────────────────────────────────────────────────────────────────
# Sample data fixtures
# ──────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_transaction_df() -> pd.DataFrame:
    """A small synthetic transaction summary DataFrame for unit tests."""
    return pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4, 5],
            "total_transactions": [10, 3, 25, 1, 8],
            "total_spend": [1500.00, 250.00, 8000.00, 45.00, 620.00],
            "avg_order_value": [150.00, 83.33, 320.00, 45.00, 77.50],
            "first_purchase": [
                date(2023, 1, 1),
                date(2024, 3, 15),
                date(2022, 6, 1),
                date(2024, 11, 1),
                date(2023, 8, 20),
            ],
            "last_purchase": [
                date(2024, 10, 1),
                date(2024, 5, 20),
                date(2024, 11, 15),
                date(2024, 11, 1),
                date(2024, 9, 30),
            ],
            "days_since_last_purchase": [60, 190, 15, 55, 70],
        }
    )
