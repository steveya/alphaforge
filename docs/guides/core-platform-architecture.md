# Core Platform Architecture

This guide describes the canonical layer boundaries established by the core
platform roadmap.

## Layer 1: Temporal semantics

`alphaforge.time` is the canonical home for shared time semantics:

- `RefPeriod`
- `ReleaseRule`
- release-rule helpers such as `FixedLagMonths`
- missingness classification

Use this layer when code needs to talk about reference periods, release timing,
or missingness explicitly. Do not treat legacy PIT import paths as co-equal
public directions.

## Layer 2: PIT flagship API

`alphaforge.pit` is the flagship analytical layer built on top of the temporal
core.

The canonical ref-period query path is:

- `RefSnapshotQuery`
- `RefRevisionQuery`
- `PITAccessor.snapshot_ref(...)`
- `PITAccessor.revisions_ref(...)`
- `PITAccessor.build_snapshot_panel_long(...)`

Lineage and causality diagnostics also live here, so PIT transforms,
explainability, and revision-aware panels share one semantic surface.

## Layer 3: Source access and routing

The canonical data-loading path is adapter-first:

- `SourceAdapter`
- `DataContext.from_adapters(...)`
- `DataContext.fetch(...)`
- `DataContext.fetch_many(...)`
- `DataContext.load(...)`

`describe(dataset)` returns a `DatasetContract`: columns, accepted query
semantics, result kind, availability precision and basis, and optional
operations. Context routing validates described queries and results. Register
multiple configurations of a provider with `named_adapters`; the routing alias
is recorded separately from the provider's source name.

`Query` describes which observations to request. `FetchPolicy` describes cache
reuse, freshness and whether partial acquisition is acceptable. These axes
remain separate: requesting a historical cutoff does not imply a refresh, and
an expired cache entry does not change a query's cutoff. Namespaced caches keep
configured sources apart and reuse only acquisitions with sufficient recorded
coverage. Legacy `max_staleness` retains its warn-and-return meaning except for
the zero threshold, which forces a refresh.

`FetchResult` distinguishes ordinary observations, one selected snapshot and
release-backed revisions. It records requested entities, failures and the
requested slices contributing fresh or cached data. A legacy `is_pit=True`
flag alone does not prove release history. FRED's selected snapshot and date
precision therefore remain distinct from timestamp-precision DTCC releases or
date-precision CFTC publication labels.

Acquisition caches and durable PIT history have separate write paths.
`ingest_fetch_result(...)` explicitly promotes complete release-backed revisions
into `PITAccessor`. It rejects snapshots, partial results and undeclared
guarantees before writing, preserves timestamp availability, and requires an
explicit `date_availability="next_day"` policy for date-only releases. That
policy uses the following UTC midnight and retains the source date in lineage.
Fetching or warming the cache alone never promotes rows into durable history.

`DataSource` and `DataContext.sources` remain for raw-loader and migration
scenarios, but they are not the long-term public direction. Older custom
adapters without a descriptor remain callable with their default fetch
signature; they do not acquire new temporal guarantees by doing so. Unsupported
prefetch and entity discovery raise `UnsupportedOperationError` rather than
returning a success-shaped empty result. See the [data sources guide](data-sources.md)
for migration details and cache policy examples.

## Layer 4: Dataset algebra and research UX

Research assembly sits in `alphaforge.features` and `alphaforge.features.dataset_spec`.

The intended composition model is:

- `DatasetSpec`
- `FeatureRequestGroup`
- built-in templates such as `LagReturnsTemplate`
  and `RollingVolatilityTemplate`
- `build_dataset(...)`

This layer should express joins, missingness policy, grouped feature families,
and notebook-friendly recipes without downstream helper scaffolding.

## Layer 5: Operations and observability

Operational data workflows build on the same canonical surfaces:

- release-aware source health via `SourceHealthPolicy`
  and `build_health_report(...)`
- deterministic archive planning via `ArchiveFetchPlanEntry`,
  `discover_archive_fetches(...)`, and `iter_yearly_archive_fetches(...)`

These APIs are intended to keep health monitoring and archival ingestion
explicit, typed, and reusable across public-web sources.

## Layer 6: Stability and migration discipline

Stability is enforced with two repo-local gates:

- `tests/contracts`
- `python -m benchmarks.pit`

Use them alongside targeted subsystem tests whenever work changes a canonical
surface or a temporary compatibility path.

## Canonical versus compatibility surfaces

Use the canonical side for new work:

| Area | Canonical surface | Compatibility-only or legacy surface |
| --- | --- | --- |
| Temporal semantics | `alphaforge.time.*` | `alphaforge.pit.release_rules`, `alphaforge.pit.missingness` |
| PIT ref queries | `snapshot_ref(...)`, `revisions_ref(...)` | `get_snapshot_ref(...)`, `get_revision_timeline_ref(...)` |
| Data loading | adapter-backed `DataContext.fetch/load/fetch_many` | `DataContext.sources`, `fetch_panel(...)`, raw `DataSource` routing |
| Configured provider routing | `named_adapters`, with explicit source selection or defaults | one implicit registration per provider |
| Cache policy | `FetchPolicy` | warn-only `max_staleness` thresholds |
| Acquired-result ingestion | `ingest_fetch_result(...)` after declared release guarantees | hand-built conversion; raw strict PIT upserts remain supported |
| PIT adapter bridge | source-adapter path | `SourceAdapterPITCompat` |
| PIT ingestion strictness | `"error"`, `"warn"`, `"coerce"` | boolean `strict=True/False` |

Those compatibility surfaces remain only to support downstream migration.
Their removal backlog is tracked in `doc/plan/active__post-migration-plan.md`.
