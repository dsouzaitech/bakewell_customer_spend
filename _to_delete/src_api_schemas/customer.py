"""
src.api.schemas.customer
========================
Pydantic v2 request / response schemas for the Customer resource.

These schemas define the API contract and are entirely independent of the
SQLAlchemy ORM models.  The separation prevents accidental exposure of
database-internal fields and makes API versioning straightforward.
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


# ──────────────────────────────────────────────────────────────────────────────
# Request schemas
# ──────────────────────────────────────────────────────────────────────────────


class CustomerCreate(BaseModel):
    """Payload for creating a new customer."""

    email: EmailStr
    first_name: str | None = Field(default=None, max_length=100)
    last_name: str | None = Field(default=None, max_length=100)
    date_of_birth: date | None = None
    acquisition_channel: str = Field(default="other", max_length=50)
    country_code: str | None = Field(default=None, min_length=2, max_length=3)
    notes: str | None = None


class CustomerUpdate(BaseModel):
    """Payload for partially updating an existing customer (all fields optional)."""

    first_name: str | None = Field(default=None, max_length=100)
    last_name: str | None = Field(default=None, max_length=100)
    date_of_birth: date | None = None
    acquisition_channel: str | None = Field(default=None, max_length=50)
    status: str | None = Field(default=None, max_length=20)
    country_code: str | None = Field(default=None, min_length=2, max_length=3)
    is_email_verified: bool | None = None
    notes: str | None = None


# ──────────────────────────────────────────────────────────────────────────────
# Response schemas
# ──────────────────────────────────────────────────────────────────────────────


class CustomerResponse(BaseModel):
    """Customer resource representation returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    external_id: str | None
    email: EmailStr
    first_name: str | None
    last_name: str | None
    date_of_birth: date | None
    acquisition_channel: str
    status: str
    country_code: str | None
    is_email_verified: bool
    created_at: datetime
    updated_at: datetime


class CustomerListResponse(BaseModel):
    """Paginated list of customers."""

    items: list[CustomerResponse]
    total: int
    limit: int
    offset: int
