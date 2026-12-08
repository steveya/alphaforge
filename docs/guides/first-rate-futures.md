# First Rate Futures Guide

`alphaforge.futures` ingests local First Rate Data futures contract files into
canonical parquet artifacts and exposes them through a `SourceAdapter`.

## Required configuration

You must provide:

- `source_dir`: directory containing the raw First Rate contract files
- `artifact_root`: directory where Alphaforge writes parquet artifacts and manifests

Optional:

- `metadata_path`: YAML override for root metadata
- `source_timezone` gives the timezone of timestamps in the input text files and defaults to `America/New_York`.
- `ALPHAFORGE_FRD_FUTURES_CONFIG`: YAML config file path

Environment variables:

- `ALPHAFORGE_FRD_FUTURES_SOURCE_DIR`
- `ALPHAFORGE_FRD_FUTURES_ARTIFACT_ROOT`
- `ALPHAFORGE_FRD_FUTURES_METADATA_PATH`
- `ALPHAFORGE_FRD_FUTURES_CONFIG`

Resolution order is explicit arguments, then YAML config, then environment variables.

## Expected raw structure

V1 expects a flat directory of contract files:

```text
source_dir/
  ES_M24_5min.txt
  ES_U24_5min.txt
  CL_N23_5min.txt
```

Each file must be a headerless six-column CSV-like text file:

```text
timestamp,open,high,low,close,volume
```

The loader rejects rows with invalid timestamps or missing and nonfinite bar values.
Normalized bar timestamps must be unique within each contract file.

Filenames must follow:

```text
<ROOT>_<MONTH><YY>_5min.txt
```

Examples:

- `ES_M24_5min.txt`
- `CL_N23_5min.txt`
- `VX_F25_5min.txt`

## Artifact structure

The loader writes a separate artifact root:

```text
artifact_root/
  manifests/
    entity_manifest.parquet
  contract_5m_sparse/
    data.parquet
  contract_5m_dense/
    data.parquet
  contract_eod/
    data.parquet
  continuous_5m_execution/
    data.parquet
  continuous_eod_research/
    data.parquet
  roll_schedules/
    data.parquet
```

Ingestion writes all Parquet files before publishing and records the previous
files in a recovery journal. If publication fails or the process stops before
commit, the next adapter read or ingestion restores the previous files under
the publication lock. Recovery requires writable artifact storage. Complete
archives can be read from a read-only directory.

Direct readers of the Parquet paths should wait for publication and recovery
to finish. The adapter coordinates each catalog or dataset read. Make a copy of
a completed archive when an application needs a fixed set of files across calls.

## Dataset definitions

- `futures.contract_5m_sparse`: observed contract bars only
- `futures.contract_5m_dense`: full 5-minute contract grid with synthetic zero-volume gap bars
- `futures.contract_eod`: daily contract OHLCV aggregated by session date
- `futures.continuous_5m_execution`: unadjusted active-contract chain keyed by execution-safe timestamps
- `futures.continuous_eod_research`: ratio-adjusted daily continuous chain for backward-looking research

Key timestamps:

- `bar_start_utc`: timestamp interpreted in the configured source timezone and converted to UTC
- `available_at_utc`: `bar_start_utc + 5 minutes`
- `session_date`: the venue-local session close date

Venue session opens and closes follow local wall-clock times across daylight-saving
changes. Off-grid observations remain in the sparse artifact. Dense bars and
EOD aggregates use the configured session grid and count only the observations
on that grid. Sessions with no observations on the grid produce no EOD row.

A continuous contract roll starts on a successor session after its trigger.
A successor without such a session leaves the current contract active. Ratio
adjustment retains the original roll gap when either leg is zero or the two
prices have different signs. Regenerating artifacts from the original files
applies these session-grid and roll rules to existing datasets.

## Example config

```yaml
source_dir: /path/to/fut_contract_price_5m
artifact_root: /path/to/alphaforge_futures_store
metadata_path: /path/to/custom_us_root_metadata.yaml
roll_min_consecutive_sessions: 2
```

## Example usage

```python
from alphaforge import FirstRateFuturesLoader, build_first_rate_futures_context

loader = FirstRateFuturesLoader.from_env()
loader.ingest()

ctx = build_first_rate_futures_context(loader.config)
adapter = ctx.adapters["first_rate_futures"]
entities = adapter.list_entities("futures.continuous_eod_research")
print(entities[:5])
```

## Metadata overrides

The package ships with default US futures metadata and a generic US fallback
pattern. If you need tighter venue rules or root-specific overrides, provide a
YAML file through `metadata_path` or `ALPHAFORGE_FRD_FUTURES_METADATA_PATH`.

## Reference terms for listed expiries

Load a frozen normalized exchange reference export with
`alphaforge.futures.FuturesReference`. The reader accepts a SHA-256 pin and
exposes the digest of the bytes it read. The bar store and the reference
export have their own source identities. Use the FirstRate contract ID
returned by the adapter as a `first_rate_futures` alias.

```python
from pathlib import Path

from alphaforge.futures import FuturesReference

reference = FuturesReference.read(Path("reference.json"))
spec = reference.resolve_alias(
    "first_rate_futures", "ZN_H26", as_of="2026-02-24T15:00:00Z"
)
print(spec.contract_id, spec.parse_price("112-16+"), spec.tick_value)
```

The JSON object contains `schema_version` set to `1`, a `contracts` array
and a `sessions` array. The repository's
`tests/fixtures/futures_reference_pilot.json` illustrates the format using
ES, ZN, CL and FESX. Its examples are bounded and the availability clocks are
test inputs. Use a dated, frozen source export for historical or paper
execution.
The ZN and CL delivery dates can be checked against the
[February 23 CME Clearing memo](https://www.cmegroup.com/content/dam/cmegroup/notices/clearing/2026/02/chadv26-080.pdf)
and the [Treasury delivery guide](https://www.cmegroup.com/trading/interest-rates/files/us-treasury-futures-delivery-process.pdf).

Each contract row supplies:

- `venue`, `root`, and `delivery_month` (`YYYY-MM`) as the canonical
  key for products with one expiry per delivery month. `aliases` maps
  source or broker namespaces to their exact dated symbols.
- `effective_from`, optional `effective_until`, `available_at`, optional
  `published_at`, and a `source` reference. Timestamps must carry a UTC
  offset and have at most six digits after the seconds field. At a decision,
  the reader uses the latest effective version known
  by that time. A newer effective row supersedes the older row, and the
  lookup fails once the newer row ends unless another version applies.
  `contract_valid_until` returns the first known boundary at which the
  selected terms stop applying. It accounts for both their explicit end
  and a superseding revision already announced by the decision cutoff.
- `calendar`, `exchange_timezone` (IANA name), `currency`, `quote_unit`,
  `price_format`, `multiplier`, and `tick_size`. Supply multiplier and
  tick size as decimal strings or integers. `treasury_32nds` supports the
  half-32nds display convention used by ZN. The price parser also accepts
  exact decimal prices, including negative commodity prices.
- `last_trade_at`, `expiry_date`, `settlement` (`cash` or `physical`),
  `first_position_date`, `first_notice_date`, and `first_delivery_date`.
  The three delivery keys are required and may be null when the source
  establishes that a deadline is inapplicable. Physical settlement
  requires a first delivery date. Dates retain their exchange-local
  meaning, with the time supplied separately where the source provides one.

Each session row supplies `calendar`, `exchange_timezone`, `session_date`,
`source`, `available_at`, optional `published_at`, and an ordered list of
half-open `intervals` as `[open, close]` timestamp pairs. An empty list
represents a known closure. An open session spans its exchange-local
date and optionally the preceding local date. A calendar identifier
uses one exchange timezone across contract and session rows.
A missing session raises `LookupError`. Query
using `reference.session(spec.calendar, session_date, as_of=decision_at)`.
Use `spec.to_record()` or `session.to_record()` when serializing a selected
version into a decision artifact.

Contract lookups also return terms for expired positions. The order planner
uses the returned session, last-trade and delivery facts to apply its own
eligibility, roll and broker cutoff policies. For Eurex bars, configure the
FirstRate loader's venue and session metadata explicitly for each root.
