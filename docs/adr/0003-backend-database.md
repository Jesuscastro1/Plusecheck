# 0003 — FastAPI with async SQLAlchemy and PostgreSQL

- Status: accepted
- Date: 2026-12-16

## Context

The future API needs typed validation, versioned schema migrations and persistent asset history.

## Decision

Use FastAPI, SQLAlchemy 2 async, asyncpg, Alembic and PostgreSQL 16 in Phase 3. Exact package pins are added when implemented; no placeholder API currently claims availability.

## Alternatives considered

SQLite is unsuitable for the specified multi-user self-host target. Django adds a broader framework than needed.

## Consequences

Real PostgreSQL integration and upgrade/downgrade tests are mandatory before the backend gate. Docker is not currently available on PATH.
