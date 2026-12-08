# Data Sources Guide

Alphaforge data access is mediated by `DataContext`.

For new code, the canonical public loading path is:

- build a context with `DataContext.from_adapters(...)`
- call `DataContext.load(...)`, `fetch_many(...)`, or `prefetch(...)`

The older `DataContext.sources` and `fetch_panel(...)` path remains available
only for backward compatibility and raw-loader flows that have not migrated to
adapters yet.

## Unified Data Layer

The unified data layer provides a single `SourceAdapter` protocol for all data
sources, whether they serve PIT macro data, market OHLCV, or bulk positioning
data. Key components:

- **`SourceAdapter`** — declares datasets through `describe` and loads them through `fetch` / `fetch_many`
- **`DatasetContract`** — supported columns, query options, temporal guarantees and optional operations
- **`SourceAdapterBase`** — default iterative `fetch_many`; unsupported optional operations raise `UnsupportedOperationError`
- **`CacheLayer`** — DuckDB-backed acquisitions and observation summaries, isolated by configured-source namespace
- **`FetchPolicy`** — cache reuse, freshness and partial-failure policy, separate from query meaning
- **`FetchResult`** — frame plus temporal guarantees, failures and acquisition provenance

### Registering adapters

```python
from alphaforge.data.context import DataContext
from alphaforge.data.sources.tiingo import TiingoAdapter
from alphaforge.data.sources.fred import FREDSourceAdapter

ctx = DataContext.from_adapters(
    TiingoAdapter(api_key="..."),
    FREDSourceAdapter(api_key="..."),
    calendars={"XNYS": cal},
    store=store,
    default_sources={"market.ohlcv": "tiingo", "macro.fred": "fred"},
)
```

`from_adapters(...)` derives the adapter map for you and automatically sets
default sources for datasets that are served by exactly one adapter.

If a dataset is served by more than one adapter, canonical routing now requires
either:

- a `default_sources` entry for that dataset, or
- an explicit `source=` on the fetch/load call

Alphaforge no longer guesses by taking the first registered adapter for an
ambiguous dataset.

Use `named_adapters` to register multiple configurations of one provider:

```python
price_ctx = DataContext.from_adapters(
    named_adapters={
        "prices_adjusted": TiingoAdapter(api_key="...", use_adjusted=True),
        "prices_raw": TiingoAdapter(api_key="...", use_adjusted=False),
    },
    default_sources={"market.ohlcv": "prices_adjusted"},
)
```

The names are routing aliases: `source="prices_raw"` selects that configured
instance. `result.source` continues to identify the provider (`"tiingo"`).
Results fetched through the context record the routing alias in `adapter_name`.

### Fetching data

```python
from alphaforge.data.query import Query

# Happy-path single-table load
result = ctx.load(
    "market.ohlcv",
    columns=["close", "volume"],
    entities=["SPY"],
    start=start,
    end=end,
)
result.data   # DataFrame
result.source # "tiingo"

# Canonical batch fetch preserves input order and lets adapters optimize
results = ctx.fetch_many(
    [
        Query(table="market.ohlcv", columns=["close"], entities=["SPY"], start=start, end=end),
        Query(table="macro.fred", columns=["value"], entities=["GDP"], start=start, end=end),
    ]
)
```

`fetch_many(...)` groups queries by the resolved adapter and delegates through
the adapter batch contract, so cache-aware sources can optimize multi-query
loads without changing the caller surface.

### Query validation and capabilities

Inspect a dataset before choosing an operation:

```python
contract = ctx.describe("market.ohlcv")
contract.columns
contract.result_kind
contract.supports_asof
contract.supports_prefetch
contract.entity_discovery
```

`start` and `end` bound `obs_date` inclusively; inverted bounds are rejected.
Dates and timezone-naive timestamps are interpreted as UTC, and a plain date
cutoff means midnight at its start. `entities=[]` selects no rows, while
`entities=None` requests an available universe only when the adapter supports
that operation. FRED and Tiingo require explicit entities. Empty `columns`
requests all available columns; identity columns remain in projected results.

Described adapters reject unsupported columns, `asof`, vintage selection and
grid alignment before acquisition with `UnsupportedQueryError`. The canonical
provider adapters currently accept only `vintage="latest"`, no `vintage_id`,
and no `grid`; use analytical PIT and calendar APIs for those operations.
`DataContext` also validates the returned schema, entity selection, observation
bounds and cutoff against the descriptor, including empty results.

Optional operations are explicit capabilities. `supports_prefetch=False` and
`entity_discovery="none"` mean the operation raises `UnsupportedOperationError`.
`entity_discovery="cached"` describes keys observed in the configured cache,
not a complete provider catalog. A supported empty acquisition remains a valid
empty result.

Custom adapters with legacy method signatures accept the default fetch path.
Passing an explicit policy requires a `policy` keyword on the called operation.

| Adapter | Dataset | Result / availability | `asof` | Prefetch / discovery |
| --- | --- | --- | --- | --- |
| `TiingoAdapter` | `market.ohlcv` | observations / none | No | Unsupported |
| `FREDSourceAdapter` | `macro.fred` | snapshot / snapshot date | Yes | Unsupported |
| `CFTCAdapter` | configured `cot.tff` / `cot.disagg` fetchers | revisions / release date | Yes | With cache / cached keys |
| `DTCCAdapter`, `DTCCFXAdapter`, `DTCCIRSAdapter` | `dtcc.ppd`, `dtcc.fx`, `dtcc.irs` respectively | revisions / release timestamp | Yes | With cache / cached keys |
| `FirstRateFuturesAdapter`, `FirstRateBarsAdapter` | configured local futures / bar datasets | observations / none | No | Unsupported / local catalog |

CFTC release dates use the existing publication-date model; they do not claim
an exact intraday publication time. Bulk CFTC and DTCC queries support
`entities=None`, and an empty selector avoids provider acquisition.

Declared adapters retain `series_key` and `obs_date` in every projection.
Snapshots and revisions also retain `asof_utc`. Request `source` explicitly
when a CFTC or DTCC result needs row-level source lineage, or pass `columns=[]`
to include the entire declared schema.

### Cache coverage and refreshes

The built-in adapters reuse a cached acquisition only when it covers the entire
requested observation interval and uses the same source options. If coverage is
missing, the adapter fetches the requested interval again. Separate cached
intervals are not combined to infer that a gap is covered. An omitted bound can
mean a provider default window, such as DTCC's recent-history default, so it only
matches another omitted bound on that side. Use explicit bounds when a specific
historical interval is required.

FRED acquisitions are isolated by their effective as-of date: the underlying
FRED loader retrieves one selected snapshot, so a later snapshot cannot answer
an earlier request. Tiingo caches adjusted and unadjusted data separately and
preserves all OHLCV fields, allowing a later query to request a different column
projection. CFTC and DTCC retain complete bulk frames, including release times
and source lineage, and apply `Query.asof` to both fresh and cached results.

The built-in DTCC daily loader aggregates the constituent reports visible at
the requested cutoff. A later cumulative file can report a trade executed on
an earlier date. The loader checks the available archive through the relevant
cutoff and discards executions outside the requested observation window. DTCC
cache entries for different cutoffs are isolated. When `start` is omitted,
the default week is anchored to the earlier of the observation end and the
availability window. Cache misses refresh the underlying DTCC HTTP listing and
report files. Injected sources own any caching below the adapter.
The canonical adapter requires an event report or file dissemination timestamp
for each contribution to a daily aggregate. Missing or date-only timestamp
evidence fails acquisition. The raw loader can still use retrieval-time
availability for exploratory reads. A custom loader that overrides the raw
fetch method is responsible for supplying release-backed `asof_utc` values.

`start` and `end` bound the canonical `obs_date` inclusively. For CFTC, the
adapter translates report-date bounds to the raw loader's publication-date
window using the existing three-business-day mapping. `prefetch(asof_range=...)`
keeps its source date-window convention: publication dates for CFTC and daily
observation dates for DTCC. Its acquired coverage can serve narrower entity
queries without downloading the bulk data again.

Choose cache behavior with `FetchPolicy`:

```python
from datetime import timedelta
from alphaforge import FetchPolicy

result = ctx.load(
    "market.ohlcv", columns=["close"], entities=["SPY"],
    start=start, end=end,
    policy=FetchPolicy(cache_mode="reuse", max_age=timedelta(hours=6)),
)
```

| Policy | Covered cache entry within `max_age` | Entry older than `max_age` |
| --- | --- | --- |
| `reuse` (default) | Reuse | Fetch again |
| `refresh` | Fetch again | Fetch again |
| `allow_stale` | Reuse | Warn with `StaleDataWarning` and reuse |

`max_age=None` places no age limit on reuse. Negative thresholds are rejected.
For compatibility, `max_staleness=timedelta(0)` forces a refresh, while a positive
legacy threshold still warns and returns old data. It does **not** become a
hard freshness requirement. Supplying both `policy` and `max_staleness` is an
error.

Refresh writes replace matching observation identities and invalidate overlapping acquired
frames, including older broader requests, so an old snapshot cannot mask a
refresh. Successful empty responses can also be cached. Each acquired frame
keeps its own freshness timestamp; fetching a different entity does not make
older data fresh.

`CacheLayer(conn, namespace="...")` isolates observations, acquisitions,
freshness and manifests for one configured source. Its read-only `namespace`
property exposes that identity without changing provider labels. Built-in
adapters derive stable namespaces where the configuration is known. An injected
CFTC fetcher or DTCC source/callable uses an instance-local in-memory cache when
given a cache connection without a namespace. To reuse acquisitions across
instances, provide an explicit `cache_namespace` that changes whenever the data
configuration changes.

Opening an older cache migrates its existing rows into the `"default"`
namespace. They remain readable through a default `CacheLayer`; configured
adapter namespaces refetch instead of inferring which configuration produced
old rows. Legacy rows without acquisition coverage also require a refetch.
Direct `CacheLayer.store` writes invalidate acquired frames for that dataset,
source and namespace. Observation-table manifests summarize stored identities;
acquired frames separately preserve full schema, dtypes and fetched interval.

Local First Rate adapters reject age thresholds, including positive legacy
`max_staleness`. A local materialization time does not establish vendor
freshness. `FirstRateBarsAdapter`
supports `refresh` to rediscover local files and clear parsed-file memoization;
`FirstRateFuturesAdapter` reads its persisted artifacts on each fetch.

### Result meaning and failures

`FetchResult.result_kind` distinguishes three guarantees:

| Kind | Meaning |
| --- | --- |
| `observations` | Observed values without declared release history; historical `asof` selection is unsupported. |
| `snapshot` | One selected vintage; `snapshot_asof` records its cutoff. It cannot reconstruct earlier vintages. |
| `revisions` | Rows carry release availability. This does not promise every revision in the source's history. |

`availability_basis` distinguishes original or modeled `release` availability
from a selected `snapshot` date; `availability_precision` is `none`, `date` or
`timestamp`. The legacy `is_pit` flag alone cannot establish these guarantees.
FRED returns a date-precision snapshot, so its selected-vintage labels must not
be treated as original release history.

`requested_entities` records the selection. `failures` contains `FetchFailure`
records and `complete` is true when no acquisition failed. A complete result
may be empty; completeness here is about acquisition success, not exhaustive
historical coverage. FRED, Tiingo, CFTC and DTCC raise `DataFetchError` on provider
failure by default. Callers that intentionally accept partial data can use
`FetchPolicy(allow_partial=True)` and inspect each failure's entity, message and
error type before using the remaining rows.

A failed bulk acquisition produces a failure with `entity=None` in explicit
partial mode. Failed acquisitions are not cached. Transformation, contract and
cache-write errors outside the provider acquisition boundary still propagate.

`acquisitions` contains per-entity or bulk `AcquisitionMetadata`. Its bounds
describe the requested slice contributing to this result; the cache separately
tracks the original fetched interval. Cache variant and namespace identify the
configured origin, including fresh acquisitions. `cached_at=None` means no
acquisition-cache timestamp is recorded; the result-level `cached_at` summarizes
the oldest reused acquisition.

### Acquisition manifests

FRED snapshots, ALFRED revisions, DTCC daily revisions, and current First Rate
futures publications attach an `AcquisitionManifest` to each successful
`AcquisitionMetadata.manifest`. Ezoic exposes the receipt separately through
`fetch_with_manifest(query)` and `get_cached_manifest()`.

The receipt identifies the source, dataset, and configured source, and gives
the acquisition ID, SHA-256 digest, acquisition clock, format version, parser
and schema versions, result kind, availability basis and precision, and units
where known. Requested observation bounds, the requested cutoff, and actual
row coverage are separate fields. Observed bounds and entities summarize the
acquired payload before consumer projection. A zero-row acquisition has
empty observed coverage. Bounds alone do not establish that there are no gaps
within a range. A failed entity appears in `FetchResult.failures`.

| Workflow | Bytes covered by the digest | Acquisition clock | Retention |
| --- | --- | --- | --- |
| FRED snapshot and DTCC daily revisions | The normalized Parquet bytes of the adapter result | Successful provider read in the adapter | A configured cache keeps the current matching acquisitions. Overlapping refreshes can replace them. |
| ALFRED revisions | The normalized Parquet bytes of the adapter result | Successful provider read in the adapter | The receipt remains available on the fetch result. The adapter does not retain the normalized Parquet bytes. |
| Ezoic public export | The HTTP response body | Original successful HTTP retrieval | The configured HTTP cache holds the current response for its cache key and partition. |
| First Rate futures | The published Parquet file for the dataset | Local materialization | The artifact directory holds the current publication. A rebuild replaces it. |

An acquisition ID identifies an event. The same bytes can be acquired twice
with the same digest and different IDs. A hit reuses the receipt and its
original acquisition clock. That clock is distinct from the source
availability carried by rows, and the FRED snapshot cutoff remains a UTC
date label. Provider corrections can change the payload at the same release
time or selected cutoff.

For cached FRED or DTCC data, `CacheLayer.get_acquisition_manifest(id)` reads
the retained receipt from the same configured namespace without calling the
provider. For First Rate, use
`FirstRateFuturesAdapter.get_acquisition_manifest(dataset)`. Ezoic can read
its receipt and rebuild the coverage summary from a cached response with the
installed parser. An absent receipt means the acquisition evidence is
unavailable. For cache and local artifact readback, the receipt must match
the payload bytes. Older cache rows and artifact roots remain readable. Refresh or
rebuild them to obtain receipts. Detached receipts document evidence and
retention, while reproducible replay requires separately retained inputs and
their versions.
Inspect the records when a result combines fresh and cached entities.
The recorded-version and pin-selection rules are specified in
[PIT availability and version identity](pit-version-identity.md).

### Extracting a PIT series

For a single-series PIT result, `result.as_timeseries(asof=...)` selects the
entire latest revision visible at the cutoff. A null latest value remains null
instead of reviving the previous value. Date and timezone-naive cutoffs mean UTC
(a plain date means midnight at its start); aware cutoffs are compared as UTC
instants. Fresh and cached frames follow the same rules, including when the
source supplies timezone-aware release timestamps.

Select an entity explicitly when a result contains more than one:

```python
prices = result.as_timeseries(entity="SPY", value_column="close")
```

The default value column is `value`. Observations with explicit result metadata
reject `asof`; snapshots serve only their own declared cutoff (the same UTC
date is accepted for date precision). For revisions, supply a cutoff to select
the historical view; omitting it selects the latest revision in the result.
Multi-entity ambiguity and duplicate observation dates after selection raise
errors instead of mixing values.

### Explicit durable PIT ingestion

Fetching and warming the adapter cache do not write durable PIT history. Use
the separate ingestion boundary when the result declares release semantics:

```python
import duckdb
from alphaforge import ingest_fetch_result
from alphaforge.pit.accessor import PITAccessor

# revision_result was acquired with release/timestamp guarantees.
pit = PITAccessor(duckdb.connect("history.duckdb"))
rows_submitted = ingest_fetch_result(pit, revision_result)
```

`ingest_fetch_result` accepts only complete `revisions` with
`availability_basis="release"` and a declared precision. It rejects observations,
snapshots, partial results and legacy results with unknown guarantees before
writing. Timestamp availability must carry a timezone and is preserved as an
instant. Date-only release availability requires an explicit conservative
choice:

```python
rows_submitted = ingest_fetch_result(
    pit, date_revision_result, date_availability="next_day",
)
```

The default `date_availability="reject"` avoids inventing an intraday release
time. `"next_day"` makes a date label available at the following UTC midnight
and records the original date in `meta_json`. An optional `series_key_map`
must cover all input keys without collisions; otherwise keys are preserved.
Ingestion validates the full frame before a strict durable write and records
provider, registration alias, dataset and acquisition provenance. The returned
count is rows submitted, including idempotent resubmissions, rather than newly
inserted rows.

### Bounded ALFRED revisions

Use the `alfred` adapter and `macro.alfred.revisions` to load an observation
interval through a provider vintage date. All three dates are required UTC
date labels. `start` and `end` are inclusive observation dates. `asof` is the
inclusive provider vintage cutoff. Earlier vintage dates can appear for
observations in the interval. The existing `macro.fred` dataset continues to
return selected snapshots.

```python
import os

from alphaforge import ingest_fetch_result
from alphaforge.data.context import DataContext
from alphaforge.data.sources.alfred import ALFRED_REVISIONS, ALFREDRevisionAdapter

ctx = DataContext.from_adapters(
    ALFREDRevisionAdapter(api_key=os.environ["FRED_API_KEY"]),
    store=store,
)
revisions = ctx.load(
    ALFRED_REVISIONS,
    columns=["value", "meta_json"],
    entities=["GDP"],
    start="2020-01-01",
    end="2024-12-31",
    asof="2025-03-31",
)
ingest_fetch_result(ctx.pit, revisions, date_availability="next_day")
```

ALFRED real-time periods carry inclusive validity dates. The result preserves
each period's start as the raw vintage label and caps the end at the request's
vintage cutoff. To compare with a FRED snapshot selected for March 31,
read the ingested revisions at April 1, 00:00 UTC. This applies the explicit
next-day availability policy to both the earliest release and later
revisions. [FRED observations API](https://fred.stlouisfed.org/docs/api/fred/series_observations.html).
[ALFRED output formats](https://alfred.stlouisfed.org/help/downloaddata#outputformats).

The API's `.` marker before an observation has a numeric value is omitted.
A `.` following a numeric period is preserved as a missing revision so
series extraction stops carrying that earlier value forward. Strict PIT
ingestion rejects a history containing a withdrawal before writing any of
that result's rows. Overlapping periods or numeric periods that expire
without an explicit replacement fail acquisition.

Each successful entity has a normalized acquisition receipt for the requested
bounds. Acquisitions are fresh and the adapter does not retain a replay
payload. Query bounds and receipt coverage describe only the acquired window.

### Compatibility boundary

These older patterns still work during migration, but they are not the
preferred public API for new code:

- `ctx.sources[...]`
- `ctx.fetch_panel(...)`
- direct `DataSource` usage as the primary loading contract

Keep using them only where a loader family has not been migrated to
`SourceAdapter` yet, or where a raw `PanelFrame` conversion is still required
internally.

Older custom adapters without `describe` remain callable through default
`DataContext` fetches, and the original five positional `FetchResult` fields
remain accepted. `ctx.describe(...)` is unsupported for those adapters until
they add a descriptor. Their unknown temporal guarantees prevent explicit
durable ingestion. Add a `policy` parameter before opting those adapters into
explicit policy calls; default calls keep the old fetch signature. Historical
non-PIT `FetchResult` instances without a `result_kind` retain their older
`as_timeseries(asof=...)` behavior without gaining a revision guarantee.

### Entry-point discovery

Adapters are registered as `alphaforge.source_adapters` entry points. Third-party packages can add their own adapters by declaring an entry point in their `pyproject.toml`:

```toml
[project.entry-points."alphaforge.source_adapters"]
my_source = "my_package.adapters:MyAdapter"
```

Discover all installed adapters:

```python
from alphaforge.data.sources import discover_adapters

available = discover_adapters()
# {'tiingo': <class TiingoAdapter>, 'fred': <class FREDSourceAdapter>, ...}
```

## Source categories

- Local/in-memory sources for tests and prototyping
- Local configurable futures sources such as `alphaforge.futures.FirstRateFuturesLoader`
- Public web source pack under `alphaforge.data.public_web`
- FRED-style macro sources
- Unified adapters under `alphaforge.data.sources`

## Query contract

Most source fetches are driven by `alphaforge.data.query.Query`, including:

- `table`
- `columns`
- `start` / `end`
- `entities`
- `asof`
- `grid`

## Registries

Some public web sources are configured through YAML registries in `alphaforge/data/registries`.

For the public-web loader pack specifically, see the
[public-web source authoring guide](public-web-source-authoring.md) for
helper-family selection, registry wiring, and validation expectations.

## Practical recommendation

For production pipelines, keep adapter instantiation and registry/version pins
explicit in one bootstrap module so dataset builds remain reproducible over
time.

## Operational helpers

For source monitoring and recurring archive-backed ingestion, see
[Source Operations](source-operations.md).

## Local futures artifacts

The First Rate futures integration is configured through explicit paths, YAML config,
or environment variables. The loader ingests a flat raw directory of
`*_5min.txt` contract files, writes canonical parquet artifacts under a separate
artifact root, and exposes those artifacts through a `SourceAdapter`.

See [First Rate futures guide](first-rate-futures.md) for the expected folder
structure, environment variables, and dataset names.

For a fixed intraday execution clock, use `FirstRateBarsAdapter.read_fx_close_marks` on
the local archive. Pass explicit timezone-naive `datetime.time` values for bar starts
and optional inclusive source-calendar dates. The result gives local bar starts, UTC
starts, UTC close availability and the native quote close. An archived file name and
SHA-256 accompany the rows. Exact missing marks stay absent, and the method does not
retain each instrument's full intraday history in the normal adapter cache.
