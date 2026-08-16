"""
database.models
===============
SQLAlchemy 2.x ORM models for the Bakewell Customer Spend platform.

Schema overview
---------------
customers
    Core customer identity table.  Stores demographics, acquisition channel,
    and segmentation metadata used downstream by feature engineering.

transactions
    Immutable ledger of every customer purchase event.  Each row represents a
    single transaction and links back to ``customers`` via a foreign key.

product_categories
    Reference table for product taxonomy.  Transactions carry a FK to this
    table so category-level aggregations are consistent across the platform.

customer_segments
    Model-assigned or rule-based segment labels with versioning support.
    A customer may appear in multiple segment sets (e.g., RFM vs. CLV).

Conventions
-----------
- All primary keys are auto-incrementing ``BIGINT`` for MySQL efficiency.
- ``VARCHAR`` lengths follow MySQL best-practice limits for indexed columns.
- All monetary amounts are stored as ``DECIMAL(12, 2)`` to avoid float rounding.
- ``TimestampMixin`` adds server-managed ``created_at`` / ``updated_at`` columns.
- ``ReprMixin`` provides readable ``__repr__`` for debugging.
"""

from __future__ import annotations

from decimal import Decimal
from enum import Enum

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, MappedColumn, mapped_column, relationship

from database.base import Base, ReprMixin, TimestampMixin


# ──────────────────────────────────────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────────────────────────────────────


class CustomerStatus(str, Enum):
    """Lifecycle state of a customer record."""

    ACTIVE = "active"
    CHURNED = "churned"
    SUSPENDED = "suspended"
    PROSPECT = "prospect"


class TransactionStatus(str, Enum):
    """Payment / fulfilment status for a transaction."""

    COMPLETED = "completed"
    REFUNDED = "refunded"
    PENDING = "pending"
    CANCELLED = "cancelled"


class AcquisitionChannel(str, Enum):
    """Marketing channel through which the customer was acquired."""

    ORGANIC = "organic"
    PAID_SEARCH = "paid_search"
    SOCIAL = "social"
    REFERRAL = "referral"
    EMAIL = "email"
    DIRECT = "direct"
    OTHER = "other"


# ──────────────────────────────────────────────────────────────────────────────
# ProductCategory
# ──────────────────────────────────────────────────────────────────────────────


class ProductCategory(Base, ReprMixin, TimestampMixin):
    """
    Reference table for the product taxonomy.

    Provides a consistent, normalised category hierarchy so that transaction
    records do not duplicate free-text category strings.
    """

    __tablename__ = "product_categories"

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    slug: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    parent_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("product_categories.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="1")

    # ── Relationships ──────────────────────────────────────────────────────────
    parent: Mapped[ProductCategory | None] = relationship(
        "ProductCategory", remote_side="ProductCategory.id", back_populates="children"
    )
    children: Mapped[list[ProductCategory]] = relationship(
        "ProductCategory", back_populates="parent"
    )
    transactions: Mapped[list[Transaction]] = relationship(
        "Transaction", back_populates="category"
    )

    __table_args__ = (
        Index("ix_product_categories_slug", "slug"),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Customer
# ──────────────────────────────────────────────────────────────────────────────


class Customer(Base, ReprMixin, TimestampMixin):
    """
    Core customer identity record.

    Fields are intentionally minimal to avoid PII sprawl.  Richer demographic
    data (address, phone, etc.) should live in a separate ``customer_profiles``
    table with appropriate access controls.
    """

    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    )
    external_id: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
        unique=True,
        index=True,
        doc="Optional external CRM / ERP identifier for cross-system joins.",
    )
    email: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        unique=True,
        index=True,
    )
    first_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    last_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    date_of_birth: Mapped[Date | None] = mapped_column(Date, nullable=True)
    acquisition_channel: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default=AcquisitionChannel.OTHER.value,
        server_default=AcquisitionChannel.OTHER.value,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=CustomerStatus.ACTIVE.value,
        server_default=CustomerStatus.ACTIVE.value,
        index=True,
    )
    country_code: Mapped[str | None] = mapped_column(String(3), nullable=True)
    is_email_verified: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    # ── Relationships ──────────────────────────────────────────────────────────
    transactions: Mapped[list[Transaction]] = relationship(
        "Transaction", back_populates="customer", cascade="all, delete-orphan"
    )
    segments: Mapped[list[CustomerSegment]] = relationship(
        "CustomerSegment", back_populates="customer", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_customers_status_channel", "status", "acquisition_channel"),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Transaction
# ──────────────────────────────────────────────────────────────────────────────


class Transaction(Base, ReprMixin, TimestampMixin):
    """
    Immutable purchase event record.

    ``amount`` represents the gross transaction value.  ``discount_amount``
    tracks any promotion applied.  Net revenue = ``amount - discount_amount``.

    The ``transaction_date`` column carries the business date of the event and
    is separate from ``created_at`` (which is the DB insertion time) so that
    backfilled historical data has accurate event timestamps.
    """

    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    )
    customer_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("customers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    category_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("product_categories.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    external_ref: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
        unique=True,
        index=True,
        doc="Order ID or receipt number from the source system.",
    )
    transaction_date: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        index=True,
    )
    amount: Mapped[Decimal] = mapped_column(
        Numeric(12, 2), nullable=False, doc="Gross transaction value."
    )
    discount_amount: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        nullable=False,
        default=Decimal("0.00"),
        server_default="0.00",
        doc="Discount applied at checkout.",
    )
    currency: Mapped[str] = mapped_column(
        String(3), nullable=False, default="GBP", server_default="GBP"
    )
    quantity: Mapped[int] = mapped_column(
        SmallInteger, nullable=False, default=1, server_default="1"
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=TransactionStatus.COMPLETED.value,
        server_default=TransactionStatus.COMPLETED.value,
        index=True,
    )
    channel: Mapped[str | None] = mapped_column(
        String(50), nullable=True, doc="Sales channel: online, in-store, marketplace, etc."
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    # ── Relationships ──────────────────────────────────────────────────────────
    customer: Mapped[Customer] = relationship("Customer", back_populates="transactions")
    category: Mapped[ProductCategory | None] = relationship(
        "ProductCategory", back_populates="transactions"
    )

    __table_args__ = (
        Index("ix_transactions_customer_date", "customer_id", "transaction_date"),
        Index("ix_transactions_date_status", "transaction_date", "status"),
    )


# ──────────────────────────────────────────────────────────────────────────────
# CustomerSegment
# ──────────────────────────────────────────────────────────────────────────────


class CustomerSegment(Base, ReprMixin, TimestampMixin):
    """
    Model-assigned or rule-based customer segment label.

    Supports multiple concurrent segmentation schemes (e.g., RFM, CLV, churn
    risk) via the ``segment_type`` discriminator column.  Each assignment
    carries a ``score`` and an ``algorithm_version`` so results are
    reproducible and comparable across model iterations.
    """

    __tablename__ = "customer_segments"

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    )
    customer_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("customers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    segment_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        index=True,
        doc="Segmentation scheme identifier, e.g. 'rfm', 'clv', 'churn_risk'.",
    )
    segment_label: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        doc="Human-readable label assigned to this customer, e.g. 'Champions'.",
    )
    score: Mapped[Decimal | None] = mapped_column(
        Numeric(8, 4),
        nullable=True,
        doc="Numeric score backing the segment assignment (e.g. probability).",
    )
    algorithm_version: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        doc="Model/algorithm version string for reproducibility tracking.",
    )
    valid_from: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        doc="Timestamp from which this segment assignment is active.",
    )
    valid_to: Mapped[DateTime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        doc="Timestamp at which this segment assignment expires (NULL = current).",
    )

    # ── Relationships ──────────────────────────────────────────────────────────
    customer: Mapped[Customer] = relationship("Customer", back_populates="segments")

    __table_args__ = (
        UniqueConstraint(
            "customer_id", "segment_type", "valid_from",
            name="uq_customer_segment_type_valid_from",
        ),
        Index("ix_segments_type_label", "segment_type", "segment_label"),
    )
