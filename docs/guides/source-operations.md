# Source Operations

This guide covers the shared operational surfaces for source health monitoring
and recurring archive-backed ingestion.

## Public-web HTTP cache

`CachedHttpClient.get_bytes(...)` returns the response bytes.
`get_response(...)` also returns the original UTC retrieval timestamp, the
payload SHA-256 digest, and an acquisition ID. The built-in HTTP cache stores
the bytes and their receipt in one file and validates the digest on reads.
Forced refresh produces a new acquisition even when the bytes match.

The default monthly cache starts a new partition when a request is made in
the next UTC month. A missing or invalid entry requires a new acquisition.

The Ezoic loader can expose the original HTTP evidence with
`fetch_with_manifest(query)` or read the current cache without contacting the
provider with `get_cached_manifest()`. The receipt describes the full export
before query filters and uses the installed parser version. A legacy custom
bytes reader can still serve Ezoic rows, with no HTTP receipt attached.
Entries written before receipts, including the separate timestamp sidecars,
are reacquired on first use because they lack a verified link between the
payload and its timestamp.

## Release-aware health reports

Use `SourceHealthPolicy` and `assess_source_health(...)` when you need a
source-level health decision at a specific `asof`.

When a source has a typed `release_rule`, Alphaforge now exposes structured
release-aware diagnostics:

- `expected_next`
- `overdue`
- `overdue_days`
- `status`
- `weight_factor`

Turn a set of health statuses into a report frame with
`build_health_report(...)`:

```python
from alphaforge.pipeline.health import (
    SourceHealthPolicy,
    assess_source_health,
    build_health_report,
)
from alphaforge.time import FixedLagMonths

policy = SourceHealthPolicy(
    expected_cadence=pd.Timedelta(days=31),
    release_rule=FixedLagMonths(months=2),
)

status = assess_source_health(
    "macro",
    latest_obs_date=pd.Timestamp("2025-01-31", tz="UTC"),
    asof=pd.Timestamp("2025-04-05", tz="UTC"),
    policy=policy,
)

report = build_health_report({"macro": status})
```

If you are already recording health through `SourceHealthTracker`, use
`tracker.report(asof)` to get the same dataframe surface from the configured
tracker.

## Archive-backed ingestion planning

Recurring public-web ingestion flows often need more than raw URLs. They need a
deterministic fetch plan with artifact names that can be reused in cache and
debug logs.

`alphaforge.data.public_web.archive` now exposes planned fetch entries via
`ArchiveFetchPlanEntry` and helper builders:

- `discover_archive_fetches(...)`
- `iter_yearly_archive_fetches(...)`

These helpers:

- keep deterministic `artifact_name` values
- preserve the resolved fetch `url`
- infer a `year` when it is present in the archive path
- handle query-string download links during archive discovery

Example:

```python
from alphaforge.data.public_web.archive import discover_archive_fetches

planned = discover_archive_fetches(
    html,
    base_url="https://example.com/archive/index.html",
    suffixes=[".zip", ".csv"],
    years=[2024, 2025],
    fallback_artifact_prefix="cftc_swaps_weekly",
)

for entry in planned:
    print(entry.url, entry.artifact_name, entry.year)
```

The archive-backed public-web loaders use this plan layer so recurring
ingestion flows and cache artifact names stay deterministic across runs.

For CFTC archive-backed loaders specifically, broken archive downloads or ZIP
parse failures now fail fast instead of being silently skipped. That keeps
historical gaps observable and prevents partial year ranges from looking like a
successful empty or truncated fetch.
