# Changelog

This page mirrors release notes from [`CHANGELOG.md`](https://github.com/steveya/alphaforge/blob/main/CHANGELOG.md).

## Unreleased

- Added offline dataset replay from a pinned bounded PIT version, recipe and fitted state. [Pinned PIT dataset replay](guides/pit-dataset-replay.md).
- Added bounded, date-precision ALFRED revision histories through `macro.alfred.revisions`. FRED selected snapshots remain available through `macro.fred`. [Data sources guide](guides/data-sources.md#bounded-alfred-revisions).

## 0.1.0

### Supported workflows

- **FRED selected snapshots.** Cache hits preserve the selected snapshot for its UTC date cutoff. A refresh can acquire revised provider data. Durable ingestion accepts complete, release-backed revisions.
- **DTCC revisions.** Repeated ingestion keeps the same revision history at exact release boundaries. Use provider-backed timestamps for intraday PIT results.
- **First Rate local artifacts.** The loader restores the last complete publication after interruption. FX close marks record UTC availability and the source file digest.
- **Ezoic cache clocks.** Cache hits preserve the original retrieval time. Exports without provider release evidence use recorded retrieval time for availability.
- **PIT publication.** Persisted transforms, pipelines, and expression graphs commit derived rows and success metadata together. A failed run rolls back. Use one active writer per local DuckDB store. Ingestion of release-backed results with declared date precision requires the explicit next-UTC-day policy.

### Install and upgrade

Install `steveya-alphaforge` from the 0.1.0 wheel with Python 3.10 or newer and DuckDB 1.4.4 or newer. Python code continues to use `import alphaforge`. Create a fresh environment when moving from the previous distribution. [Installation guide](getting-started/installation.md).

Back up the local store and keep source files and acquisition receipts. Rebuild affected DTCC history from complete release-backed revisions and regenerate First Rate artifacts in a separate directory before switching readers. [PIT migration notes](guides/pit-migrations.md).

### Changes

- Validated the 0.1 wheel with DuckDB 1.4.4 as the minimum. The release gate covers FRED selected snapshots, repeatable timestamped DTCC revision ingestion, First Rate restart recovery and exact FX close marks, Ezoic cache availability, and single-writer PIT rollback. Upgrade in a fresh environment and follow the [PIT migration notes](guides/pit-migrations.md) when rebuilding affected stores and artifacts.
- Added exact local-clock First Rate FX close selection with UTC bar availability and source archive hashes.
- Renamed the Python distribution to `steveya-alphaforge`. Applications continue to use `import alphaforge`. The installation guide covers the transition to first-party GitHub release artifacts.

- Documented a verified, commit-pinned GitHub installation and removed links to the unrelated PyPI distribution.
- Preserved original availability timestamps across public-web HTTP cache hits. Cached bytes and retrieval metadata now publish together, and unverifiable legacy entries are reacquired.
- Made PIT transforms, pipelines, and expression graphs commit rows, overwrite deletions, and successful run metadata together. Failed runs roll back and cannot anchor incremental execution.
- Added versioned acquisition manifests for FRED snapshots, DTCC daily revisions, Ezoic exports, and First Rate futures publications. Receipts track payload identity, original acquisition time, observed coverage, and retention.

- Corrected provider parsers, registry selectors, archive coverage, and timestamp normalization. Latest-only public exports now use retrieval time for availability when release evidence is unavailable.
- Fixed late-report DTCC daily aggregation and cache isolation by cutoff, strict adapter projection and normalized row identities, and microsecond PIT persistence checks.
- Fixed First Rate CSV validation, DST-sensitive session grids, and roll selection. Artifact publication restores prior files when replacement fails.
- Declared the HTTP dependency used by the FRED and Tiingo adapters for clean installs.
- Applied historical cutoffs after acquisition and before selecting market revisions. Kept unproven DTCC timestamps out of canonical PIT results and kept authentication headers on the original HTTP request.
- Preserved injected adapter calls through instance-local caches, and resolved collisions between session labels and explicit closes during dataset alignment.

- Added declared adapter query/result contracts, explicit `FetchPolicy`, configured cache namespaces, and `named_adapters` routing for multiple configurations of one provider. Legacy `max_staleness` thresholds keep their warn-only behavior; older caches migrate into the default namespace.
- Extended `FetchResult` with result kind, release/snapshot basis, precision, requested entities, failures and acquisition provenance. Series extraction requires an entity choice for ambiguous results and prevents reusing a selected snapshot as another vintage.
- Added explicit `ingest_fetch_result(...)` for complete release-backed revisions. Snapshots, unknown guarantees and partial results are rejected; date-only releases require an explicit next-UTC-day policy and retain their original labels in lineage.
- Built-in adapters now reject unsupported query fields and optional operations explicitly. Provider failures raise by default, with per-entity/bulk failure metadata available through opt-in partial acquisition. Local First Rate adapters declare observation semantics and reject unsupported age thresholds.

- Fixed PIT cutoff enforcement and cache coverage in FRED, CFTC and DTCC adapters; preserved Tiingo OHLCV fields and DTCC source lineage across cache hits. Cache refreshes now replace observation identities and retain complete acquisition frames.
- Preserved derived missing-state revisions through PIT snapshots, pipelines and expression graphs, including same-vintage corrections; retained full calculation history for incremental revision-path transforms.
- Fixed UTC vintage comparison and optional batch-release fallback; PIT series extraction now accepts aware timestamps and preserves a latest null revision.
- Fixed exchange session dates, daily feature/target alignment, empty-feature schemas and feature-family join ordering. Feature materialization IDs now include the effective training slice, so legacy entries are recomputed.
- Fixed soybean oil/meal identifiers, complete swaps archive ranges and CoT archive selection across publication-year boundaries. Added offline regressions and isolated fixture HTTP caches.

- Added unified data layer with `SourceAdapter` protocol, `SourceAdapterBase` mixin, `FetchResult`/`CacheManifest` value types, and `CacheLayer` (DuckDB-backed PIT/market cache).
- Added built-in source adapters: `TiingoAdapter` (market OHLCV), `FREDSourceAdapter` (macro PIT), `CFTCAdapter` (CoT positioning), `DTCCAdapter` (swap derivatives).
- Added `alphaforge.source_adapters` entry-point group and `discover_adapters()` for plugin-style adapter registration.
- Added `SourceAdapterPITCompat` bridge allowing unified `SourceAdapter` instances to be used through the legacy `PITAdapter` interface.
- Extended `DataContext` with `adapters`, `default_sources`, `fetch()`, `fetch_many()`, `prefetch()` — fully backward compatible.
- Moved PIT transforms from positioning into `alphaforge.data.transforms` (`cot_pit`, `dtcc_pit`, `utils`).
- Fixed type annotation errors in `pit/accessor.py` and `pit/models.py` (stale `type: ignore` comments, TypedDict narrowing, and `ast.Call` attribute access error codes).
- Added PIT contract version API (`PIT_CONTRACT_VERSION`, `get_pit_contract_version`) and migration guide support.
- Added ingestion policy modes for PIT upserts: `strict=\"error|warn|coerce\"` (`bool` remains backward compatible).
- Added release selection helpers: `list_release_stream(...)` and `resolve_release(...)`.
- Added union-vintage utility: `list_union_vintages(..., mode=\"event|calendar\")`.
- Added expression graph APIs: `explain_expression_graph(...)`, `preview_expression_graph(...)`, `apply_expression_graph(...)`.
- Added snapshot panel builder: `build_snapshot_panel(series_specs, asof, align=..., join=...)`.
- Added PIT transform pipeline orchestration (`PITPipelineSpec`, `PITPipelineStep`, `preview_pipeline`, `apply_pipeline`, `explain_pipeline`) with dependency-safe execution.
- Added PIT pipeline metadata/run tracking tables and accessors (`list_pipelines`, `list_pipeline_runs`) for reproducible run history.
- Added incremental pipeline controls (`incremental`, `since_asof`, `since_run_id`) and deterministic effective as-of anchor resolution.
- Added PIT cross-series `op="binary"` transforms (`add`/`sub`/`mul`/`div`) with deterministic lineage and causality-preserving execution.
- Added cross-series transform lineage payloads with per-input source as-of timestamps and multi-input transform metadata.
- Expanded PIT task utilities with `revision_event_stream(...)` and `revision_volatility(...)`.
- Enhanced staleness helper output (`forward_fill_with_staleness`) with `source_obs_date` and `age`.
- Added CI-verified runnable PIT docs examples (`tests/test_docs_pit_examples.py`) and a dedicated `docs-examples` CI job.
- Added PR guard script (`scripts/check_pit_docs_sync.py`) and CI job to enforce PIT docs + changelog updates when PIT public interfaces change.
- Added PIT typed exception hierarchy for deterministic contract/error handling.
- Added strict PIT ingestion validation API (`PITValidationReport`, `validate_pit_observations`) and made strict validation the default for `upsert_pit_observations`.
- Tightened transform parameter contracts with per-operator key validation and canonical normalization.
- Added `PITAccessor.preview_transform(...)` and dict-based transform spec compatibility.
- Added explicit `allow_experimental=True` gating for `axis=\"revision_path\"`.
- Updated transform engine contract so `auto` prefers DuckDB for supported specs and falls back deterministically to Python when configured.
- Expanded `PITTransformResult` with requested engine and fallback metadata.
- Tightened `PITDataSource` query contract (`pit.snapshot` requires `asof`; unsupported vintage modes now fail explicitly).
- Added PIT query helpers: `PITDataSource.snapshot_query(...)` and `PITDataSource.observations_query(...)`.
- Added canonical PIT table and PIT accessor for snapshot and revision timeline queries.
- Added reference period keys and PIT ref-based queries for snapshot ranges and revision timelines.
- Added PIT transform engine (`apply_transform`, `list_transforms`) with lineage/run tables.
- Added PIT safety toolkit (`ReleaseLagPolicy`, `effective_asof`, `pit_leakage_report`).
- Added `PITDataSource` with `pit.snapshot` and `pit.observations` contracts.
- Added PIT helper tasks for vintage selection, revision analytics, staleness, and YoY/QoQ transforms.
- Added experimental `revision_path` transforms for `diff`, `lag`, `rolling`, and `expanding`.
