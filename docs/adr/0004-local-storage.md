# 0004 — Local audio storage behind an interface

- Status: accepted
- Date: 2026-12-16

## Context

Self-hosting should avoid unnecessary services while allowing future storage migration.

## Decision

Implement StorageBackend with a LocalStorage backend in Phase 3. Store opaque generated paths beneath the configured audio root; enforce upload limits and path containment.

## Alternatives considered

Default S3 or MinIO adds another service. Keeping audio blobs in PostgreSQL increases database and backup load.

## Consequences

Audio remains private application data, excluded from source control. Backups must cover database and audio together. Remote storage is a later implementation.
