# 0005 — Next.js and generated OpenAPI types

- Status: accepted
- Date: 2026-12-16

## Context

Phone and laptop clients need guided capture and a contract that cannot silently drift from the API.

## Decision

Use Next.js App Router with React versions supported by the selected current Next release in Phase 4. Generate API types from the Phase 3 OpenAPI schema. Phase 0 wires TypeScript, ESLint, Prettier and Vitest only.

## Alternatives considered

A Vite SPA remains viable but the brief prefers Next routing. Handwritten API types are rejected because of contract drift.

## Consequences

No React or Next runtime is installed before Phase 4. The scaffold build is a TypeScript check, not a production web build. See https://nextjs.org/docs/app/getting-started/installation for current compatibility.
