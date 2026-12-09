# PIT Migration Notes

This guide tracks PIT contract versions and required migration actions for breaking validation or API behavior changes.

## Template

- **Version:** semantic version string
- **Date:** YYYY-MM-DD
- **Change Type:** breaking | non-breaking
- **Summary:** short statement of what changed
- **Required Actions:** concrete migration steps for downstream projects

## Entries

### Reader-observed UTC cutoffs

Existing version IDs and exact reads work with histories created before
visibility capture. Collect fresh observations on the existing lineage to
resolve wall-clock cutoffs. Historical gaps have no inferred visibility.
See [reader-observed UTC cutoffs](pit-version-identity.md#reader-observed-utc-cutoffs).

### Bounded recorded history

Start each lineage from a verified bounded PIT replay pin. Adoption
retains the rows and provenance present at capture. Use the returned
commit IDs in research recipes that need to reproduce accepted corrections.
See [the supported ingestion scope](pit-version-identity.md#exact-committed-history).

### Slice request constructors

The snapshot, observation-history and maturity helpers compile typed requests
for `select_slices`. When migrating a loop, keep its observation convention
and exact decision clock. Give requests unique IDs across combined
schedules and use the returned request summaries to retain empty positions.

### Bounded slice batches

`select_slices` adds a bounded batch reader for repeated decision cutoffs.
Existing series readers remain available. When migrating a loop, assign
one request ID per intended series and decision, preserve exact cutoff and
observation bounds, and compare source identities as well as selected values.
The replay store checks every request against the pin's recorded scope.
Pin capture now uses the caller's catalog and schema search path. Check and
recapture pins made with a nondefault search path by older releases.
On DuckDB 2, finish reading pending results on the caller's connection before
starting a batch selection or pin capture.

### Staleness and source identity

`forward_fill_with_staleness` now uses off-grid observations and computes
age from the row supplying the carried non-null value. Recompute existing
outputs if they used irregular target dates or inputs with missing values.
Use `align_pit_snapshot` where explicit missing values and release lineage
are part of the result contract.

### Snapshot tape reference bounds

`build_snapshot_tape` now honors the `freq` and `obs_date_anchor` supplied in
`SnapshotSeriesSpec`. Regenerate tapes that used explicit start-anchored
reference bounds and verify the newly selected observations. The tape reports
the stored observation date. The panel reports it as `source_obs_date` when
it aligns the displayed date to month or quarter end.

### Pipeline and expression graph run history

Existing run records remain readable with `list_pipeline_runs` and
`list_expression_graph_runs`. A successful run ID still anchors incremental
execution for the same pipeline or graph. Upgrading the run writers requires
no migration of existing history.

### Recorded PIT replay and 1.0 acceptance

Open a backed-up 0.1.0 store with the candidate and verify its existing
snapshots, cache receipts, and fitted state before taking a first bounded
pin. The pin captures the rows retained at adoption. Each acquisition ID
still comes from its recorded lineage. Create a separate store when
rebuilding a history from a different availability policy.
[Pinned replay release gate](pit-release-acceptance.md).

### ALFRED date-precision histories

Applications that need revision histories can opt into `macro.alfred.revisions`.
Rebuild in a separate store when moving from FRED selected snapshots so the
snapshot cutoffs and durable next-UTC-day timestamps do not mix. The new
route requires inclusive observation bounds and a separate provider vintage
cutoff. Preserve the provider labels in lineage when comparing an existing
snapshot with the rebuilt history. [ALFRED source guide](data-sources.md#bounded-alfred-revisions).

### Distribution upgrade

- Create a fresh environment for the `steveya-alphaforge` distribution and
  its migrated consumers. Continue importing PIT APIs from `alphaforge`.
  Record the installed version with `alphaforge.__version__` and the PIT
  contract version with `get_pit_contract_version()`.
  See the [installation guide](../getting-started/installation.md).
- Use DuckDB 1.4.4 or newer for the 0.1 workflows. Back up the old store and
  retain source bytes and acquisition receipts before upgrading.

### 0.1.0 derived publication

- Give each local store one active writer. Separate workers can use separate
  stores. Read connections can observe the last committed publication.
- Commit or roll back caller-managed DuckDB transactions before invoking
  persisted transforms, pipelines, expression graphs, or pipeline and graph
  previews. The accessor owns the transaction for each of those calls. A
  standalone transform with `persist=False` can still read inside a caller
  transaction.
- Pass only successful pipeline or graph run IDs to `since_run_id`. Use
  `since_asof` to specify a cutoff directly. New failed run records report zero
  committed rows and no watermark. Review and recompute affected windows if an
  older failed run may have partially published derived rows.

### 0.1.0 parser and loader corrections

- Refetch BEA PCE, SIDRA IPCA, EIA national gasoline and affected B3 monetary
  volume and CoT FX series. Rebuild downstream data that used the prior labels,
  filters or units. The public-web source catalog lists the corrected IDs and
  provider options.
- Built-in DTCC adapters use new cache identities for cutoff-specific daily
  aggregates. Reacquire and rebuild any persisted history that used the old
  daily publication timestamps. Use a fresh PIT store and explicitly ingest
  complete revisions with provider-backed release instants. Current-only public
  exports use retrieval time where historical release evidence is unavailable.
- For durable PIT writes, pass timezone-aware release instants representable
  in microseconds. Finer timestamps raise a validation error before insertion.
  Review previously ingested data if its upstream clock supplied finer
  timestamps, since earlier storage could have rounded them down.
- Rerun the First Rate futures loader from the original local contract files
  into a new artifact directory to pick up corrected venue session times,
  grids and roll schedules. Verify the regenerated outputs before switching
  readers to that directory.

### 0.1.0 acquisition contracts — 2026-09-16

- Acquired results now declare observations, a selected snapshot or release-backed
  revisions, together with availability basis and precision. `is_pit=True`
  alone does not establish release history. FRED selected snapshots must not
  be promoted as if their vintage labels were original release timestamps.
- Use `ingest_fetch_result(pit, result)` for explicit durable promotion of a
  complete release-backed revision result. Snapshot, unknown and partial results
  are rejected before writes. Timestamp precision preserves aware instants;
  date-only releases default to rejection and require
  `date_availability="next_day"` to become available at the following UTC
  midnight, with the original date preserved in lineage. Raw strict PIT upsert
  rules remain unchanged.
- Older custom adapters and the first five positional `FetchResult` fields
  remain usable for default acquisition. Add a descriptor and explicit result
  guarantees before using the new ingestion boundary. The legacy date-based
  `SourceAdapterPITCompat` bridge now rejects missing descriptors and incompatible
  timestamp/observation contracts before fetching; it does not provide vintage
  discovery or establish intraday release availability.
- Select `entity=` for multi-series extraction and `value_column=` for market
  fields. A selected snapshot can be extracted only at its own cutoff (the same
  UTC date for date precision). Fetching and prefetching continue to affect the
  acquisition cache only; durable writes require the explicit ingestion call.

See the [data sources guide](data-sources.md#explicit-durable-pit-ingestion) for
ingestion examples, cache namespace upgrades, policy migration and capability
checks.

### 0.1.0 correctness fixes — 2026-09-11

- Derived values that later become unavailable now produce null invalidation
  revisions. Snapshots preserve those nulls, including same-vintage corrections
  and downstream pipelines/graphs. Initial warm-up nulls remain omitted; strict
  raw ingestion still rejects null required fields.
- Existing persisted derived histories are not repaired automatically. Rerun the
  corresponding transform, pipeline or expression graph over the affected
  as-of range, including the first invalidating release. Repeated runs preserve
  invalidations with either overwrite setting.
- Experimental revision-path window calculations now use all prior revision
  history before restricting output to an incremental watermark. Recompute
  affected incremental outputs; `allow_experimental=True` remains required.
- Vintage selection compares UTC instants, interpreting plain dates and naive
  datetimes as UTC. Optional batch release lookups fall back to supported single
  requests. No caller signature changes are required for these fixes.
- Canonical adapter cache reads require recorded acquisition coverage, preserve
  complete columns, and enforce observation bounds and PIT cutoffs. Legacy cache
  rows without acquisition metadata are refetched rather than trusted as full
  history. Rebuild dependent datasets if they previously consumed leaked or
  incomplete cached observations.

### Version 2.2.0

- **Date:** 2026-04-05
- **Change Type:** non-breaking
- **Summary:** Stabilized the typed ref-period PIT query surface around `RefSnapshotQuery` / `RefRevisionQuery` and the canonical `snapshot_ref(...)` / `revisions_ref(...)` APIs, while keeping the older direct helper methods as compatibility wrappers.
- **Required Actions:**
  1. Existing `get_snapshot_ref(...)` and `get_revision_timeline_ref(...)` callers remain valid; no forced migration is required.
  2. Prefer `snapshot_ref(...)` and `revisions_ref(...)` with typed query objects or equivalent mappings for new code so `freq` and `obs_date_anchor` normalization happen in one place.
  3. Fresh environments no longer need an out-of-band `pytz` install for PIT/docs examples because timezone support is declared in package metadata.

### Version 2.1.0

- **Date:** 2026-03-10
- **Change Type:** non-breaking
- **Summary:** Added adjusted PIT `splice`, explicit PIT fold generators, and filtered vs retrospective snapshot-tape contracts.
- **Required Actions:**
  1. Existing transform, pipeline, and expression-graph code remains valid without changes.
  2. Use `splice` instead of hand-rolled continuation logic when ratio/additive adjusted PIT continuation is required.
  3. Prefer `iter_walk_forward_folds(...)`, `iter_purged_kfold_folds(...)`, and `build_snapshot_tape(...)` for training/validation/filtering loops so as-of semantics are explicit.

### Version 2.0.0

- **Date:** 2026-02-28
- **Change Type:** non-breaking
- **Summary:** Added ingestion policy modes (`strict="error|warn|coerce"`), release selection helpers, expression graph APIs, union-vintage utility, and snapshot panel builder.
- **Required Actions:**
  1. Existing `strict=True/False` calls remain valid; `False` now maps to warn semantics explicitly.
  2. Downstream nowcast release-rank logic can migrate to `list_release_stream(...)` and `resolve_release(...)`.
  3. Prefer expression graph APIs for multi-input PIT bridge features to standardize lineage and as-of alignment.


### Version 2.0.1

- **Date:** 2026-03-04
- **Change Type:** non-breaking
- **Summary:** Fixed stale `type: ignore` comments and TypedDict narrowing in `pit/models.py` and `pit/accessor.py`. No runtime behavior change.
- **Required Actions:** None.

### Version 2.0.2

- **Date:** 2026-03-12
- **Change Type:** non-breaking
- **Summary:** Code-quality fixes only — import block sorting, removal of unused imports, and mypy type-narrowing assertion in `iter_walk_forward_folds`. No public API or runtime behavior change.
- **Required Actions:** None.
