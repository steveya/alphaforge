# PIT API Contract

This guide defines stable contracts for PIT ingestion, transforms, and data-source queries.

The repo-local regression gates for this contract live in
[Core Platform Contracts And Benchmarks](contracts-and-benchmarks.md).

## Error model

PIT uses typed exceptions:

- `PITError`
- `PITContractError`
- `PITValidationError`
- `PITUnsupportedOperationError`
- `PITExperimentalFeatureError`
- `PITCausalityError`
- `PITEngineError`

Use these for deterministic handling in client code instead of parsing generic error strings.

## Transform spec contract

`PITTransformSpec` is the canonical transform input. `PITAccessor` also accepts a mapping with equivalent fields.

Allowed operators by axis:

- `obs_path`: `resample`, `aggregate`, `rolling`, `expanding`, `lag`, `diff`, `pct_change`, `ffill`, `binary`, `coalesce`, `splice`, `path_apply`
- `revision_path` (experimental): `rolling`, `expanding`, `lag`, `diff`

Unknown parameter keys are rejected per operator.

`binary` operator contract (`obs_path` only):

- `right_series_key` (required)
- `operator` in `add | sub | mul | div`
- `join` in `inner | left | right | outer` (default `inner`)
- optional `fill_value`

`coalesce` operator contract (`obs_path` only):

- `input_series_key` is the highest-precedence source
- `other_series_keys` is required and defines fallback precedence order
- output alignment is on the union of obs dates visible inside each as-of snapshot
- row lineage records `selected_input_series_key` and `selected_input_asof_utc`

`splice` operator contract (`obs_path` only):

- `right_series_key` is required
- `adjustment` is required and must be `ratio` or `add`
- optional `transition_periods >= 0` controls PIT-safe linear blending during handoff
- optional `join` controls obs-date alignment and defaults to `outer`
- calibration uses the last overlapping non-null point visible in the same as-of snapshot
- if no overlap is visible yet, adjusted handoff rows remain unavailable until calibration exists
- row lineage records:
  - left/right source as-of timestamps
  - anchor obs date
  - anchor left/right values
  - computed scale/offset
  - transition weights

`pct_change` / `ffill` contract (`obs_path` only):

- `pct_change` requires `periods > 0` and matches pandas `fill_method=None`
- `ffill` accepts optional `limit > 0`

Aggregation contract:

- `resample`, `aggregate`, `rolling`, and `expanding` support `first`, `last`, `min`, `max`, `mean`, `sum`, `count`, `std`, `var`
- `std` and `var` follow sample statistics semantics (`ddof=1`)

## Pipeline contract

`PITPipelineSpec` defines a named collection of `PITPipelineStep` nodes with optional dependencies.

- each step has unique `name`
- `depends_on` must reference existing step names
- execution order is deterministic and dependency-safe
- step transforms use the same validation/engine/experimental contracts as `apply_transform`

Pipeline APIs:

- `PITAccessor.explain_pipeline(...)`
- `PITAccessor.preview_pipeline(...)`
- `PITAccessor.apply_pipeline(...)`
- `PITAccessor.list_pipelines(...)`
- `PITAccessor.list_pipeline_runs(...)`

Incremental controls:

- `incremental=True` enables anchored execution
- `since_asof` sets an explicit as-of anchor
- `since_run_id` anchors to a prior pipeline run
- if no explicit anchor is provided, incremental runs anchor to the previous successful run’s max output as-of

## PIT fold contract

PIT fold generators operate on explicit as-of grids and yield `PITFoldSpec` outputs.

Fold output fields:

- `fold_id`
- `fold_mode` in `walk_forward | purged_kfold`
- `train_asofs`
- `validation_asofs`
- `purge`
- `embargo`

Fold APIs:

- `iter_walk_forward_folds(...)`
- `iter_purged_kfold_folds(...)`

Semantics:

- folds are derived from sorted unique as-of timestamps
- purge and embargo are counts on the provided as-of grid, not business-day offsets
- walk-forward folds are decision-safe by construction because training as-ofs are strictly earlier than validation as-ofs

## PIT tape contract

`PITTapeSpec` defines a snapshot-tape materialization request:

- `series_specs`
- `step_asofs`
- `mode` in `filtered | smoothed_research`
- optional `terminal_asof` for retrospective materialization

Tape API:

- `build_snapshot_tape(...)`

Tape output columns:

- `step_asof_utc`
- `materialized_asof_utc`
- `obs_date`
- `series_key`
- `series_alias`
- `value`
- `source_asof_utc`
- `sequence_mode`

Mode semantics:

- `filtered` is the default live/validation-safe mode. Each step uses only data visible at that step’s own as-of.
- `smoothed_research` is explicit retrospective mode. Each step uses a terminal retrospective as-of and requires `allow_research=True`.

## Engine contract

PIT transforms support two execution backends:

- `duckdb`: built-ins (`resample`, `aggregate`, `rolling`, `expanding`, `lag`, `diff`, `pct_change`) with supported parameters
- `python`: full operator coverage (including `ffill`, `coalesce`, `splice`, `path_apply`, and `binary`)

- `engine="auto"` -> uses `duckdb` for supported specs, otherwise `python`
- `engine="python"` -> uses `python`
- `engine="duckdb"`:
  - `on_engine_mismatch="error"` -> raises `PITEngineError`
  - `on_engine_mismatch="fallback"` -> uses `python` and records `fallback_reason`

`PITTransformResult` reports both requested and effective engine.

## Experimental gating

`axis="revision_path"` requires explicit opt-in:

- `allow_experimental=False` (default) -> raises `PITExperimentalFeatureError`
- `allow_experimental=True` -> executes allowed revision-path ops

`start_asof` and incremental watermarks restrict emitted revision-path rows,
not the history used by lag, difference, rolling, or expanding calculations.
Incremental results match a full-history calculation at the same cutoff.

## Derived publication

One persisted `apply_transform`, `apply_pipeline`, or `apply_expression_graph`
call owns one DuckDB transaction. The release-anchored GDP graph uses the same
boundary. The transaction publishes derived rows,
overwrite deletions, specification metadata, and successful run records
together. Pipeline steps and graph nodes see earlier writes from the same run.
Other connections see the last committed publication until the transaction
commits.

On an error, the accessor rolls back the whole run and records a failed attempt
after rollback when the connection and run identity are available. A failed
attempt reports zero committed rows and has no output watermark. Pipeline step
and graph node counts in failed records describe completed or attempted work.
Automatic incremental execution uses successful history, and `since_run_id`
must reference a successful run of the same pipeline or graph.

Pipeline and graph run history records the requested observation and as-of
bounds, the requested resume cutoff and run ID, and the resolved effective
start separately. `list_pipeline_runs` and `list_expression_graph_runs`
return those timestamps in UTC. A successful run that publishes no rows
records zero rows and has no output watermark.

Use one writer for the local store. A competing-writer commit conflict can
leave an initially empty run table unable to retain records on older DuckDB
versions. Concurrent writers to the same store are outside this publication
contract.

Use a connection with no caller-managed transaction for these calls and for
pipeline or graph previews. The accessor rejects an open transaction before
making any changes. Those previews roll back their temporary writes, and
`apply_transform(..., persist=False)` can read from a caller transaction.

## Ingestion validation contract

`upsert_pit_observations(..., strict=...)` supports ingestion policy modes:

- `strict="error"` (or `True`): enforce PIT validation before writes.
- `strict="warn"` (or `False`): continue write and emit `PITValidationWarning`.
- `strict="coerce"`: repair/drop irrecoverable rows deterministically before write.

Error mode rejects:

- missing required columns
- nulls in required fields
- duplicate PIT keys in the input frame
- invalid timestamps/timezone issues in release/asof columns
- future rows (`obs_date > asof_utc`)

`validate_pit_observations(df)` returns a `PITValidationReport` for preflight checks.

Derived materialization has a missing-state boundary: once a derived observation
has a value, a later undefined or removed output is stored as a null revision.
Latest snapshots retain this missingness until a subsequent valid revision.
Initial warm-up nulls are omitted. The rule applies to single-input and
multi-input transforms, pipelines, and expression graphs; bounded runs also
invalidate values persisted by earlier runs. These rows use the existing nullable
storage and permissive materialization write policy. Public strict raw ingestion
continues to reject null required fields.

Persisted results created before this behavior require recomputation over the
affected as-of range. Materialization also invalidates an existing output when a
source correction makes the result undefined at the same vintage; repeated runs
preserve that invalidation without requiring `overwrite=True`.

## Release helper contract

`list_quarterly_target_releases_asof_multi` falls back to individual queries if
the adapter's optional batch method is absent or raises `NotImplementedError`.
A successfully returned empty batch remains an empty result.

`select_vintage_for_asof` and `validate_no_lookahead` normalize all supported
`date`, `datetime`, and `Timestamp` inputs to UTC instants. Naive inputs are UTC;
dates mean midnight UTC. Vintage selection returns the original selected object.

## Ref query contract

Typed ref-period PIT queries use:

- `RefSnapshotQuery`
- `RefRevisionQuery`

Public execution APIs:

- `PITAccessor.snapshot_ref(query)`
  - accepts `RefSnapshotQuery` or a mapping with equivalent fields
  - returns a `Series` indexed by typed `RefPeriod` values
  - requires explicit `freq` when both `start_ref` and `end_ref` are omitted
  - supports `obs_date_anchor="start" | "end"` for series whose stored
    observation dates are period-start or period-end keyed
  - normalizes `freq` to canonical `RefFreq` values before execution and stores
    the resolved `freq` / `obs_date_anchor` on the output `Series.attrs`
- `PITAccessor.revisions_ref(query)`
  - accepts `RefRevisionQuery` or a mapping with equivalent fields
  - returns a revision timeline indexed by `asof_utc`
  - resolves the input ref to a canonical `RefPeriod` before execution
  - names the output with the canonical ref-entity id form and stores the
    resolved `RefPeriod` on `Series.attrs["ref_period"]`

Compatibility wrappers:

- `get_snapshot_ref(...)`
- `get_revision_timeline_ref(...)`

remain supported during migration, but they are compatibility helpers rather
than the preferred public surface.

The nowcast-style contract coverage for this surface lives in
`tests/contracts/test_nowcast_pit_contract.py`.

Release stream helpers for reference periods:

- `list_release_stream(series_key, ref, asof=None, freq=None)`
  - returns one ref-period stream ordered by `asof_utc` with `release_rank`, `is_first`, and `is_latest`.
- `resolve_release(series_key, ref, policy=..., asof=None, freq=None)`
  - supports policies: `"first"`, `"latest"`, `{"mode":"rank","rank":n}`, `{"mode":"horizon","horizon":...}`.

## Series explainability contract

Persisted derived series can be inspected with:

- `get_series_lineage(series_key, start_obs=None, end_obs=None, start_asof=None, end_asof=None, limit=...)`
- `explain_series(series_key, start_obs=None, end_obs=None, start_asof=None, end_asof=None, limit=...)`

`get_series_lineage(...)` returns row-level provenance columns including:

- `lineage_kind`
- `transform_id`
- `graph_id`
- `node_name`
- `input_series_keys`
- `source_asof_utc`
- `selected_input_asof_utc`
- `source_asof_by_series_utc`
- `max_source_asof_utc`
- `causality_status`

`lineage_kind` values:

- `raw`
- `transform`
- `expression_graph`
- `derived` for other persisted lineage payloads

`causality_status` values:

- `raw`
- `ok`
- `unknown`
- `violation`
- `experimental`

`explain_series(...)` summarizes the row-level lineage into:

- unique input series keys
- transform ids
- expression graph ids
- row counts and derived-row counts
- aggregate causality status counts
- a boolean `causality_safe` summary flag

## Expression graph contract

Expression graphs define deterministic, dependency-ordered multi-series PIT transforms.

- `explain_expression_graph(...)`
- `preview_expression_graph(...)`
- `apply_expression_graph(...)`

Expression grammar v1:

- operators: `+`, `-`, `*`, `/`, parentheses
- function calls: `lag(alias, n)`, `diff(alias, n)`
- no arbitrary callable execution

Each node applies deterministic as-of alignment using union vintages of direct inputs.

## Vintage union and snapshot panel contract

- `list_union_vintages(series_keys, start, end, mode=\"event|calendar\")`
- `build_snapshot_panel(series_specs, asof, align=\"month_end|quarter_end\", join=...)`
- `build_snapshot_panel_long(series_specs, asof, align=\"month_end|quarter_end\")`
- `build_snapshot_tape(pit, spec)`

Snapshot panel semantics:

- `get_snapshot_multi(...)` returns batch rows with:
  - `series_key`
  - `obs_date`
  - `source_asof_utc`
  - `value`
- `build_snapshot_panel_long(...)` returns aligned long rows with:
  - `series_key`
  - `series_alias`
  - `obs_date`
  - `source_obs_date`
  - `source_asof_utc`
  - `value`
- `build_snapshot_panel(...)` is the wide pivot over the aligned long form and
  preserves explicit `join` semantics (`inner | left | right | outer`)
- `SnapshotSeriesSpec` supports per-series `release_policy` plus optional
  `start_ref`, `end_ref`, `freq`, and `obs_date_anchor` for explicit ref-aware
  bounds
- panel alignment is deterministic and explicit; aligned panel dates do not
  discard the underlying source observation or source vintage metadata

The panel and tape resolve reference bounds with the same `freq` and
`obs_date_anchor`. The tape keeps the stored date in `obs_date`.
The aligned panel keeps it in `source_obs_date`.

At a given cutoff, `first` and `latest` choose the earliest and latest
eligible recorded release for each observation. `rank` selects an exact,
one-based position in those releases. An unavailable rank yields no row for
that observation. Explicit missing values occupy a release position and retain
the selected row and its clock. `horizon` selects the latest eligible release
at or before the stored observation timestamp plus the requested duration.
`FrozenResolver` keeps its capped fallback. `TargetPolicy` ranks non-null
target values and reports their original release row ranks separately.

`align_pit_snapshot` carries complete predecessor rows from an already
selected one-series snapshot. The result keeps the supplied snapshot cutoff,
selected observation and release timestamps, and explicit missing rows.
See [revision analytics and staleness helpers](pit.md#revision-analytics-and-staleness-helpers).

## Bounded slice batches

`PITAccessor.select_slices(requests)` reads one committed view in the caller's
catalog and schema. A temporary table shadowing the PIT table is rejected.
With DuckDB 2, finish reading outstanding results on the connection before
batch selection or pin capture. Both methods raise `PITContractError` if
DuckDB prevents reading the caller's settings, leaving pending rows available.
Use `DatasetReplayStore.select_slices(pin, requests)` to read the verified frozen
scope of a retained pin. The batch can repeat or reorder cutoffs. Each request
ID must be unique. A request supplies an inclusive `PITObservationBounds`
interval, or a `SnapshotSeriesSpec` with both reference bounds and its
observation anchor.

```python
from alphaforge import PITCutoff, PITObservationBounds, PITSelectionRequest, SnapshotSeriesSpec

request = PITSelectionRequest(
    request_id="formation-1",
    series=SnapshotSeriesSpec("score.EUR"),
    cutoff=PITCutoff(cutoff, boundary="exclusive"),
    observation_bounds=PITObservationBounds(cutoff - max_age, cutoff),
    observations="latest_observation",
)
result = pit.select_slices([request])
```

Cutoffs and instant bounds require timezone-aware timestamps in UTC years
1 through 9999. An exclusive cutoff hides a
release available exactly at that instant. Sub-microsecond bounds are
compared on DuckDB's microsecond storage grid while the returned request
retains the original cutoff. Stored clocks use UTC microsecond timestamps.
Requested clocks retain their original precision, including when wide dates
and nanosecond cutoffs require a pandas object column. A newest-observation request first chooses the
newest observation with an eligible release, then applies its release policy.

`result.rows` is ordered by request and source observation. Each row retains
the requested cutoff and boundary, source observation, effective release,
raw release time, revision ID, value, source, and stored lineage JSON. An
explicit missing release remains a row. Lineage JSON can include acquisition
receipts when the store recorded them.

`result.requests` has one row per request, including empty ones. It reports
normalized bounds, count, and `matched`, `no_match`, or `rank_unavailable`.
An exact or newest observation with eligible events below the requested rank
reports `rank_unavailable`. Newest requests also report their candidate
observation. On replay, `result.pit_pin` identifies the verified frozen
scope. `coverage` describes that scope or reports `unknown` for live reads.
A pin verifies retained data, including gaps. Provider coverage requires its
own evidence.

### Constructing slice requests

- `snapshot_requests(series, cutoffs, observation_bounds=...)` reads the same
  bounded observation window at each cutoff. Supply instant bounds or put
  both reference endpoints on the series specification.
- `observation_history_requests(series, observation, cutoffs)` follows one
  observation over several decisions. A revision can appear at several
  cutoffs. Use `get_revision_path_multi` for each actual release event once.
- `maturity_requests(series, anchors, offsets, boundary=...)` evaluates each
  observation at one or more elapsed durations from its supplied anchor.
  Pass pairs of observation and timezone-aware anchor timestamp, then pandas
  `Timedelta` offsets. The function adds offsets in UTC and returns requests in
  observation order, then offset order. Resolve session calendars and retain
  anchor evidence in the consumer before constructing requests.
  A cutoff must fit a pandas timestamp at exact nanosecond or microsecond
  precision within UTC years 1 through 9999.

The history and maturity constructors require a series with neither
reference endpoint set. Use a `RefPeriod` to apply the series' reference
frequency and observation anchor, or a timezone-aware `Timestamp` to select
one exact stored observation. Request IDs are deterministic within each
returned tuple, including repeated cutoffs and offsets. Assign distinct IDs
when combining schedules that would reuse an ID. All constructors return
requests for either the live reader or the pinned reader.

For a nowcast, choose feature cutoffs from the times forecasts were made,
record the fit cutoff separately, and use a maturity grid to resolve target
labels. A target selected ten days after its reference anchor can differ from
the first recorded release. For a Currency Factors signal, use direct
`PITSelectionRequest` objects when each formation date has a different
age-bounded window. Record the signal cutoff and the formation timestamp
separately. The earlier signal cutoff governs score eligibility.

### Select an exact committed version

`PITRecordedHistory.select_slices(version_id, requests)` applies the same
request contract inside a verified committed version. The returned
`recorded_version` has the lineage ID, exact version ID, and commit
sequence. Its request coverage is `recorded_scope`. See the
[recorded history contract](pit-version-identity.md#exact-committed-history).

For a wall-clock cutoff, use `PITRecordedHistory.resolve_visibility(cutoff)`
to resolve the version from independent local reader observations. Then pass
the exact version ID to `select_slices`. The resolver returns `None` outside
verified intervals. See [reader-observed UTC cutoffs](pit-version-identity.md#reader-observed-utc-cutoffs).

## PIT contract versioning

Use `alphaforge.__version__` to record the installed `steveya-alphaforge`
distribution version alongside research results. Use the PIT contract API to
record the version of the PIT guarantees those results depend on.

Version API:

- `PIT_CONTRACT_VERSION`
- `get_pit_contract_version()`

Migration entries for contract/validation changes are recorded in `docs/guides/pit-migrations.md`.

## Data-source query contract

`PITDataSource` remains the legacy/raw-loader `DataSource` bridge into PIT
storage. Canonical PIT access lives on `PITAccessor`, but when a panel-style
integration still needs the `DataSource` contract, `PITDataSource` exposes
these table semantics:

- `pit.snapshot`
  - requires `Query.asof`
  - supports only `Query.vintage == "latest"`
  - rejects `Query.vintage_id`
- `pit.observations`
  - supports only `Query.vintage == "latest"`
  - rejects `Query.vintage_id`

Both tables keep `value` and `asof_utc` in projected results. `entities=[]`
selects no rows. `fetch_panel` preserves intraday event times and applies the
cutoff to panel timestamps and known availability. Legacy observations without
release metadata keep unknown availability.

Durably stored PIT observation and release timestamps must be representable in
microseconds. Writes with finer precision raise `PITValidationError` before
insertion because the existing DuckDB tables use `TIMESTAMP`.

Use `PITDataSource.snapshot_query(...)` and `PITDataSource.observations_query(...)` helper constructors for safe defaults.


## Type annotations

All public PIT APIs carry complete type annotations. `release_policy` parameters accept `ReleaseSelectionPolicy | Mapping[str, Any] | str`; the TypedDict union is narrowed internally before key access.

`iter_walk_forward_folds` uses a type-narrowing assertion to guarantee `required_train` is a non-None `int` after the guard that requires at least one of `train_size` or `min_train_size` to be provided.
