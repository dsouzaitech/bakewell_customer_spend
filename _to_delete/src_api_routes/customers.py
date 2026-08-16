"""
src.api.routes.customers
========================
FastAPI router for the ``/customers`` resource.

Endpoints
---------
GET    /customers           — paginated customer list
POST   /customers           — create a new customer
GET    /customers/{id}      — fetch a single customer
PATCH  /customers/{id}      — partial update
DELETE /customers/{id}      — delete a customer
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from database.models import Customer
from src.api.dependencies import get_db
from src.api.schemas.customer import (
    CustomerCreate,
    CustomerListResponse,
    CustomerResponse,
    CustomerUpdate,
)
from src.database.repository import BaseRepository
from src.utils.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/customers", tags=["customers"])


def _get_repo(db: Session = Depends(get_db)) -> BaseRepository[Customer]:
    return BaseRepository(db, Customer)


@router.get("", response_model=CustomerListResponse, summary="List customers")
def list_customers(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    repo: BaseRepository[Customer] = Depends(_get_repo),
) -> CustomerListResponse:
    """Return a paginated list of all customers."""
    items = repo.get_all(limit=limit, offset=offset)
    total = repo.count()
    return CustomerListResponse(
        items=[CustomerResponse.model_validate(c) for c in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "",
    response_model=CustomerResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create customer",
)
def create_customer(
    payload: CustomerCreate,
    repo: BaseRepository[Customer] = Depends(_get_repo),
) -> CustomerResponse:
    """Create and persist a new customer record."""
    customer = repo.create(**payload.model_dump())
    logger.info("Created customer id={id} email={email}", id=customer.id, email=customer.email)
    return CustomerResponse.model_validate(customer)


@router.get("/{customer_id}", response_model=CustomerResponse, summary="Get customer")
def get_customer(
    customer_id: int,
    repo: BaseRepository[Customer] = Depends(_get_repo),
) -> CustomerResponse:
    """Fetch a single customer by primary key."""
    customer = repo.get(customer_id)
    if customer is None:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found.")
    return CustomerResponse.model_validate(customer)


@router.patch("/{customer_id}", response_model=CustomerResponse, summary="Update customer")
def update_customer(
    customer_id: int,
    payload: CustomerUpdate,
    repo: BaseRepository[Customer] = Depends(_get_repo),
) -> CustomerResponse:
    """Partially update an existing customer."""
    update_data = {k: v for k, v in payload.model_dump().items() if v is not None}
    if not update_data:
        raise HTTPException(status_code=400, detail="No fields provided for update.")
    try:
        customer = repo.update(customer_id, **update_data)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return CustomerResponse.model_validate(customer)


@router.delete(
    "/{customer_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete customer",
)
def delete_customer(
    customer_id: int,
    repo: BaseRepository[Customer] = Depends(_get_repo),
) -> None:
    """Delete a customer by primary key."""
    deleted = repo.delete(customer_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found.")
