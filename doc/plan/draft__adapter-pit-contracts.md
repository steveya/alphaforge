# Adapter acquisition and PIT contracts

**Status:** Local implementation and validation complete; uncommitted, not landed
**Date:** 2026-09-16
**Tracking:** User-approved follow-up to the September repository review

This document records the approved adapter design work alongside
`draft__pit-review-remediation.md`. It is not an active or mirrored Linear
queue. Automatic approval review rejected the earlier external issue creation;
no ticket IDs, external statuses or synchronization are inferred here.

## Objective

Make acquisition meaning, cache behavior and durable PIT promotion explicit.
Callers must be able to distinguish observations, selected snapshots and
release-backed revisions; unsupported operations and failed acquisitions must
not appear to succeed with silently incomplete data.

The implementation stays shallow: one shared contract/policy module, result
metadata, existing adapter implementations, a namespaced cache and one explicit
ingestion boundary. It does not add a general source framework, recover missing
provider history, change raw strict PIT ingestion, or automatically promote
cached rows into durable history.

## Ordered local checklist

1. **Query and capability contract**
   - [x] Add `DatasetContract`, `FetchPolicy` and typed acquisition/unsupported
     errors in `alphaforge/data/contracts.py`.
   - [x] Reject invalid query bounds and validate declared columns, entity
     selectors, temporal options and result schemas at context boundaries.
   - [x] Preserve default loading for older custom adapters without descriptors.
2. **Result semantics and extraction**
   - [x] Extend `FetchResult` without changing the first five positional fields.
   - [x] Distinguish result kind, release/snapshot basis and availability precision.
   - [x] Record requested entities, failures, contributing acquisition slices,
     cache provenance and registration alias.
   - [x] Require an entity selection for ambiguous series extraction, preserve
     null revisions, and restrict snapshots to their own selected cutoff.
3. **Cache policy and configured identity**
   - [x] Implement explicit reuse/refresh/allow-stale lookup behavior while
     preserving legacy `max_staleness` semantics.
   - [x] Isolate acquisitions, observation writes, manifests and invalidation by
     namespace; expose a read-only namespace property.
   - [x] Migrate pre-namespace databases into `"default"` and preserve source labels.
   - [x] Retain interval-coverage, overlap invalidation, empty acquisition and
     transaction rollback regressions.
4. **Adapter integration and routing**
   - [x] Register multiple configured providers through `named_adapters` and
     preserve aliases separately from provider source names.
   - [x] Finish source descriptors, stable default namespaces, explicit injected
     source namespaces and per-acquisition metadata.
   - [x] Verify provider failures are errors by default and explicit partial
     mode retains failures; unsupported optional operations raise.
   - [x] Verify local raw-bar policy behavior and legacy custom-adapter boundaries.
5. **Explicit durable PIT promotion**
   - [x] Add `ingest_fetch_result(...)` with complete release-revision checks,
     schema validation, collision-free key mapping and preserved provenance.
   - [x] Preserve aware timestamp availability; reject date labels by default
     and support explicit next-UTC-midnight availability with original metadata.
   - [x] Keep strict raw upserts unchanged; reject snapshot/unknown/partial
     results before writes and cover empty input.
   - [x] Restrict the date-only legacy PIT bridge to compatible declared contracts.
6. **Documentation and validation**
   - [x] Finish data-source and architecture guides, changelog mirrors and the
     migration entry after the corresponding adapter tests pass.
   - [x] Run strict documentation build and offline example/API checks.
   - [x] Complete root integration tests, lint/type checks and independent review.

## Validation evidence

- Core contract, cache, result and explicit ingestion tests passed together
  before source integration (78 tests at that checkpoint).
- Cache property regression failed first; the isolated cache suite then passed
  all 33 tests, including file-backed migration and reopen.
- Result, ingestion and legacy bridge targeted validation passed 53 tests at
  the PIT implementation handoff.
- Source integration validation passed 112 tests at handoff, including the
  DTCC-to-durable-PIT integration. Root's shared core validation passed 49 tests,
  including snapshot/schema checks and local-bar catalog refresh.
- Root's combined offline suite passed 675 tests, with 8 network tests
  deselected and 30 warnings. Full Ruff, diff whitespace checks and the PIT
  documentation synchronization guard passed.
- Strict MkDocs build passed. Offline guide checks verified public imports,
  named routing, descriptor inspection, ordered batches, empty selectors,
  explicit cache policy, market-series extraction and both timestamp/date
  durable ingestion examples without contacting providers.
- Full mypy validation passed with no issues in 149 source files using
  `/private/tmp/alphaforge-adapter-validation/bin/python -m mypy --no-incremental alphaforge`.
  That temporary virtual environment uses the miniforge system packages plus
  the already-declared `types-pytz` development dependency installed only under
  `/private/tmp`; no user or project environment was changed.
- Root integration and independent review are complete, including regression
  coverage for three follow-up concerns. The working tree remains uncommitted.
- Root integration owns the final validation and landing decision.

## Migration and completion criteria

Consumers should choose explicit cache policy, give injected cached sources a
stable configuration namespace, and register multiple configurations under
distinct routing aliases. Existing caches remain available in `"default"`,
while configured adapters refetch rather than guess old provenance.

Fetch and prefetch affect acquisition caches only. Durable ingestion requires
declared release-backed revisions; FRED selected snapshots do not qualify.
CoT date precision needs an explicit conservative date policy. Callers that
allow partial acquisition must inspect failures before using results, and such
results cannot be promoted through `ingest_fetch_result`.

Completion requires verified source capabilities, migration-safe cache reuse,
source/fresh/cached parity, strict documentation validation and root integration
review. Local checklist completion does not imply a commit, merge or external
ticket transition.
