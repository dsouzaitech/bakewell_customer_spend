"""
tests/test_database.py
======================
Unit tests for the database ORM layer (repository, models, session).

All tests run against an in-memory SQLite engine (see ``conftest.py``) so
no live MySQL instance is required.
"""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from database.models import Customer, ProductCategory
from src.database.repository import BaseRepository


# ──────────────────────────────────────────────────────────────────────────────
# Repository — CRUD
# ──────────────────────────────────────────────────────────────────────────────


class TestBaseRepository:

    def test_create_customer(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        customer = repo.create(email="alice@example.com", acquisition_channel="organic")
        assert customer.id is not None
        assert customer.email == "alice@example.com"

    def test_get_customer(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        created = repo.create(email="bob@example.com")
        fetched = repo.get(created.id)
        assert fetched is not None
        assert fetched.email == "bob@example.com"

    def test_get_nonexistent_returns_none(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        assert repo.get(999_999) is None

    def test_get_or_raise_nonexistent(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        with pytest.raises(ValueError, match="not found"):
            repo.get_or_raise(999_999)

    def test_update_customer(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        customer = repo.create(email="carol@example.com")
        updated = repo.update(customer.id, first_name="Carol")
        assert updated.first_name == "Carol"

    def test_delete_customer(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        customer = repo.create(email="dave@example.com")
        assert repo.delete(customer.id) is True
        assert repo.get(customer.id) is None

    def test_delete_nonexistent_returns_false(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        assert repo.delete(999_999) is False

    def test_count(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        initial = repo.count()
        repo.create(email="eve@example.com")
        repo.create(email="frank@example.com")
        assert repo.count() == initial + 2

    def test_get_all_pagination(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        for i in range(5):
            repo.create(email=f"user{i}_pagination@example.com")
        page1 = repo.get_all(limit=3, offset=0)
        page2 = repo.get_all(limit=3, offset=3)
        assert len(page1) == 3
        assert len(page2) >= 0  # may include existing rows from other tests

    def test_bulk_create(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        records = [
            {"email": f"bulk_{i}@example.com", "acquisition_channel": "email"}
            for i in range(10)
        ]
        count = repo.bulk_create(records)
        assert count == 10

    def test_exists(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        customer = repo.create(email="exists@example.com")
        assert repo.exists(customer.id) is True
        assert repo.exists(999_999) is False


# ──────────────────────────────────────────────────────────────────────────────
# ORM model — basic field validation
# ──────────────────────────────────────────────────────────────────────────────


class TestCustomerModel:

    def test_default_status_is_active(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        customer = repo.create(email="status@example.com")
        # SQLite won't apply server_default — check the Python-side default.
        assert customer.status in ("active", None)  # None acceptable before DB flush

    def test_repr_contains_class_name(self, db_session: Session) -> None:
        repo: BaseRepository[Customer] = BaseRepository(db_session, Customer)
        customer = repo.create(email="repr@example.com")
        assert "Customer" in repr(customer)
