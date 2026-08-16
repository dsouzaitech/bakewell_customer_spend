"""
src.database.repository
=======================
Generic repository base class implementing common CRUD operations.

The Repository pattern decouples domain logic from SQLAlchemy query mechanics.
Each entity that needs database access extends :class:`BaseRepository` and
gets ``get``, ``get_all``, ``create``, ``update``, ``delete``, and ``count``
for free.  Entity-specific queries are added as methods on the subclass.

Usage
-----
    from sqlalchemy.orm import Session
    from database.models import Customer
    from src.database.repository import BaseRepository

    class CustomerRepository(BaseRepository[Customer]):
        pass

    with SessionLocal() as db:
        repo = CustomerRepository(db, Customer)
        customer = repo.get(customer_id=1)
"""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from sqlalchemy.orm import Session

from database.base import Base
from src.utils.logging import get_logger

logger = get_logger(__name__)

ModelT = TypeVar("ModelT", bound=Base)


class BaseRepository(Generic[ModelT]):
    """
    Generic CRUD repository for a SQLAlchemy ORM model.

    Parameters
    ----------
    db:
        An active SQLAlchemy :class:`~sqlalchemy.orm.Session`.
    model:
        The ORM model class this repository manages.
    """

    def __init__(self, db: Session, model: type[ModelT]) -> None:
        self.db = db
        self.model = model

    # ── Read ──────────────────────────────────────────────────────────────────

    def get(self, record_id: int) -> ModelT | None:
        """
        Fetch a single record by primary key.

        Returns
        -------
        ModelT | None
            The ORM instance, or ``None`` if not found.
        """
        return self.db.get(self.model, record_id)

    def get_or_raise(self, record_id: int) -> ModelT:
        """
        Fetch a single record by primary key, raising ``ValueError`` if absent.
        """
        obj = self.get(record_id)
        if obj is None:
            raise ValueError(
                f"{self.model.__name__} with id={record_id} not found."
            )
        return obj

    def get_all(self, limit: int = 100, offset: int = 0) -> list[ModelT]:
        """
        Fetch a paginated list of records.

        Parameters
        ----------
        limit:
            Maximum number of records to return.
        offset:
            Number of records to skip (for pagination).
        """
        return (
            self.db.query(self.model)
            .limit(limit)
            .offset(offset)
            .all()
        )

    def count(self) -> int:
        """Return the total number of records in the table."""
        from sqlalchemy import func

        result = self.db.query(func.count()).select_from(self.model).scalar()
        return result or 0

    def exists(self, record_id: int) -> bool:
        """Return ``True`` if a record with ``record_id`` exists."""
        return self.get(record_id) is not None

    # ── Write ─────────────────────────────────────────────────────────────────

    def create(self, **kwargs: Any) -> ModelT:
        """
        Create and persist a new record.

        Parameters
        ----------
        **kwargs:
            Column values passed as keyword arguments.

        Returns
        -------
        ModelT
            The newly created, DB-refreshed ORM instance.
        """
        obj = self.model(**kwargs)
        self.db.add(obj)
        self.db.commit()
        self.db.refresh(obj)
        logger.debug(
            "Created {model} id={id}", model=self.model.__name__, id=getattr(obj, "id", "?")
        )
        return obj

    def update(self, record_id: int, **kwargs: Any) -> ModelT:
        """
        Update fields on an existing record.

        Parameters
        ----------
        record_id:
            Primary key of the record to update.
        **kwargs:
            Fields to update.

        Returns
        -------
        ModelT
            The updated ORM instance.

        Raises
        ------
        ValueError
            If no record with ``record_id`` exists.
        """
        obj = self.get_or_raise(record_id)
        for key, value in kwargs.items():
            setattr(obj, key, value)
        self.db.commit()
        self.db.refresh(obj)
        logger.debug(
            "Updated {model} id={id}", model=self.model.__name__, id=record_id
        )
        return obj

    def delete(self, record_id: int) -> bool:
        """
        Delete a record by primary key.

        Returns
        -------
        bool
            ``True`` if the record was deleted, ``False`` if it did not exist.
        """
        obj = self.get(record_id)
        if obj is None:
            return False
        self.db.delete(obj)
        self.db.commit()
        logger.debug(
            "Deleted {model} id={id}", model=self.model.__name__, id=record_id
        )
        return True

    def bulk_create(self, records: list[dict[str, Any]]) -> int:
        """
        Bulk-insert a list of dicts as new records.

        Uses :meth:`~sqlalchemy.orm.Session.bulk_insert_mappings` for
        performance — suitable for large batch inserts.

        Parameters
        ----------
        records:
            List of dicts mapping column names to values.

        Returns
        -------
        int
            Number of records inserted.
        """
        if not records:
            return 0
        self.db.bulk_insert_mappings(self.model, records)  # type: ignore[arg-type]
        self.db.commit()
        logger.info(
            "Bulk inserted {n} {model} records", n=len(records), model=self.model.__name__
        )
        return len(records)
