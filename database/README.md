# database/

This directory contains the SQLAlchemy ORM layer and all raw SQL artefacts for the Bakewell Customer Spend Intelligence Platform.

---

## Files

| File | Purpose |
|---|---|
| `schema.sql` | Complete MySQL 8.x DDL — creates the database, all tables, indexes, and foreign keys |
| `seed.sql` | Placeholder for synthetic seed data (populated by the Python data generation pipeline) |
| `base.py` | SQLAlchemy `DeclarativeBase` shared by all ORM models |
| `database.py` | Engine factory — reads connection settings from environment variables |
| `session.py` | `SessionLocal` factory and `get_db` FastAPI dependency |
| `models.py` | SQLAlchemy ORM model definitions (mirrors `schema.sql`) |

---

## Schema overview

```
customers           Core customer identity
products            Product catalogue
transactions        Immutable purchase event ledger
monthly_spend       Pre-aggregated monthly spend per customer
customer_features   Derived ML feature vectors per customer
training_metrics    Model training run metadata and metrics
evaluation_results  Per-customer model evaluation outputs
monthly_predictions Forward-looking revenue predictions
```

All tables use:
- **InnoDB** storage engine
- **utf8mb4** charset / **utf8mb4_unicode_ci** collation
- `BIGINT UNSIGNED` auto-increment primary keys
- Server-managed `created_at` / `updated_at` timestamp columns

---

## Setup

### 1. Create the MySQL database and apply the schema

```bash
# One-shot: create DB + all tables
mysql -u root -p < database/schema.sql
```

### 2. Verify

```bash
mysql -u root -p bakewell_spend -e "SHOW TABLES;"
```

Expected output:

```
customers
products
transactions
monthly_spend
customer_features
training_metrics
evaluation_results
monthly_predictions
```

### 3. Run Alembic migrations (for subsequent schema changes)

After the initial schema is in place, all future changes should go through Alembic:

```bash
# Generate a new migration
make db-migrate MSG="add churn_flag to customers"

# Apply pending migrations
make db-upgrade

# Roll back one step
make db-downgrade
```

> **Important:** Do not run `database.database.create_tables()` in production.  
> Use `schema.sql` for the initial setup and Alembic for all subsequent changes.

---

## ORM vs. SQL

The Python application interacts with the database **exclusively** through the SQLAlchemy ORM (INSERT, UPDATE, SELECT, DELETE).  The schema is **created and owned by `schema.sql`** — not by Python.  This separation means:

- The schema is reviewable and executable without Python.
- Database administrators can apply migrations independently of the application deployment.
- Alembic generates incremental migration scripts that match the ORM model definitions.
