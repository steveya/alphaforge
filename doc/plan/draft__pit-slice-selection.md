# Point-in-time slice selection

This is the API design for selecting histories, revision paths, and
decision-specific feature windows from Alphaforge. Existing snapshot, tape,
and replay APIs are the implementation base. The goal is a common information
set for strategy experiments, with enough lineage to explain why a value, a
missing observation, or a revised result was selected.

## Coordinates and selection order

Use three independent coordinates for a series. Select an observation instant
or reference period, apply an effective availability cutoff, and resolve the
recorded store state from which revisions are eligible. Within that state,
filter releases by the cutoff, choose a release for each in-scope observation,
then select all requested observations or the newest reference observation.
A late revision to January can appear in the release-event history while
February still supplies a feature that asks for the newest reference period.

The raw provider vintage label, effective availability, acquisition receipt,
and recorded commit have distinct meanings. A dated ALFRED release uses the
declared next-UTC-day policy in the durable store. A download that arrives before
the store accepts it can be present in the acquisition log and absent from a
strategy run. A policy that uses observed retrieval availability requires that
evidence to be recorded separately. [Availability and version identity](../../docs/guides/pit-version-identity.md).

| Selection | Request construction | Result |
| --- | --- | --- |
| Vertical snapshot or strip | One cutoff or a cutoff schedule over the same observation window | History visible at each cutoff |
| Horizontal snapshot path | One observation and several cutoffs | What each decision could see for the same observation |
| Horizontal release path | One observation and a release interval | Actual recorded events with their release identities |
| Diagonal or maturity strip | One or more cutoff offsets per reference period or event | All periods evaluated at the specified maturity |
| Decision-specific window | Per-decision observation bounds and an order or formation deadline | A trailing history or latest eligible observation per decision |
| Recorded history | Fixed observation and availability cutoff over a sequence of store versions | Which accepted corrections and lineage changed the selected cell |

Use `get_revision_path_multi` for actual release paths. The same revision can
appear in several cells of a snapshot path because it is still eligible.
Release-event paths return the events once and keep the release clock.
[Existing PIT read contract](../../docs/guides/pit-api-contract.md).

## Proposed retrieval API

Names and signatures below describe the proposed public contract. The initial
batch reads one store state and reuses `SnapshotSeriesSpec` for series identity,
reference-period bounds, anchor, and release policy.

```python
@dataclass(frozen=True)
class PITSelectionRequest:
    request_id: str
    series: SnapshotSeriesSpec
    cutoff: pd.Timestamp
    start_obs: pd.Timestamp | None = None
    end_obs: pd.Timestamp | None = None
    observations: Literal["all", "latest_observation"] = "all"
    cutoff_boundary: Literal["inclusive", "exclusive"] = "inclusive"

@dataclass(frozen=True)
class PITSelectionResult:
    rows: pd.DataFrame
    requests: pd.DataFrame
    pit_version: str | None

# On PITAccessor. Read the current committed state.
pit.select_slices(requests: Sequence[PITSelectionRequest]) -> PITSelectionResult

# On DatasetReplayStore. Resolve and verify the retained state before reading.
archive.select_slices(
    pit_version: str, requests: Sequence[PITSelectionRequest]
) -> PITSelectionResult
```

Each request has one series and a unique caller-supplied ID. Cutoffs may repeat
or come in any order. Multiple series for the same decision can use distinct
request IDs mapped to that decision. Return request order, then ascending
observation order within each request. Reject duplicate IDs before reading.
An empty batch returns typed empty tables.

- Supply inclusive `start_obs` and `end_obs` in UTC, or inclusive `start_ref`
  and `end_ref` in `series`. Both bounds are required for this API. An exact
  observation repeats the same bound. Reject mixed reference and instant bounds.
  Resolve references with the declared frequency and start or end anchor.
  Keep the source observation identity when a presentation layer relabels periods.
- Require timezone-aware availability cutoffs and normalize to UTC. Inclusive
  means the release at the cutoff is eligible. Exclusive supports pre-event
  reads. Compare against the actual stored precision. With microsecond
  storage, compare inclusive to the floor using `<=` and exclusive to the ceil
  using `<`. Never approximate the boundary by subtracting an arbitrary epsilon.
- Resolve a single consistent read view per call, even if execution batches
  the requests internally. An unpinned result reports a null `pit_version`.
  The archive method reports the exact verified pin. It fails before reading
  results if the pin is missing, altered, or the requested series, observation
  bounds, or upper cutoff exceed the pin's declared scope. A pin describes
  the frozen recorded rows, including gaps. Coverage claims about the
  provider require additional evidence.
- `rows` is the long result. Include request ID, series key, requested cutoff
  and cutoff boundary, exact selected observation, effective release time,
  stored revision ID when present, and the value. Keep release evidence,
  acquisition IDs, and recorded-version provenance accessible. Expose unknown
  provenance explicitly. A selected missing value is a row. It retains the
  original missing state and release identity.
- `requests` has one row per request with its normalized bounds, selected row
  count, outcome, and coverage evidence. An empty interval has no synthetic
  observation row. For a dense panel over a known calendar or universe, emit
  explicit exact-observation requests so empty cells can be joined back by
  request ID. Report absence in the recorded scope. Reserve claims about a
  missing provider release for verified source coverage.

For the new selection path, `first` and `rank` count recorded release events
including explicit missing events. A requested rank that has yet to appear is
unavailable. Label ranking over non-null values and the old frozen resolver's
capped fallback remain separately named behaviors. A recorded first or third
event qualifies as the provider's official first or third print only with
complete early-history evidence. A same-release correction occupies the same
logical release position at different recorded versions. If distinct logical
events collide at the stored key, require disambiguation before ranking.

The existing horizon is a bound relative to the stored observation anchor.
For new maturity selections, require an explicit anchor and an offset type.
Support reference-period end and a supplied series of timestamped events first.
A first-release anchor can reuse the audited release path when the first event
is established. Elapsed time uses a `Timedelta`. Session offsets use a named
calendar and explicit decision clock. Pin the calendar policy and the resolved
cutoffs in the recipe. Release-rank selection and fixed elapsed maturity may
form different diagonals.

## Slice construction and alignment

Ship the single-state batch before adding convenience constructors. Functions
can compile grids into `PITSelectionRequest` sequences without performing IO.

```python
snapshot_requests(series, cutoffs)
observation_history_requests(series, observation, cutoffs)
maturity_requests(series, observations, *, anchor, offsets, calendar=None)
```

A rectangular strip expands requested observations and cutoffs. A maturity band
expands each anchor over an explicit offset grid. A continuous interval of
release events uses the release-path API. A decision-specific query can
construct requests directly, for example with a cutoff derived from the prior
session close and an observation window bounded by a maximum age. Preserve
caller IDs through all paths.

Keep alignment separate from revision eligibility. Apply freshness limits
against a named clock, either the selected source observation or the effective
release. A limit flags a selected row stale without falling back to another
release. Backward alignment of an already eligible stream carries a complete
selected row with its value, source observation, release clock, and status.
A strict path preserves an explicit missing state. Legacy imputation choices
remain explicit and carry the identity of the row that supplied the value.
The first alignment change covers off-grid observations, explicit nulls,
and exact tolerance boundaries.

## Recorded store history

Use the existing archive for bounded frozen states. An acquisition receipt
can predate acceptance, a writer can roll back, and an upsert can replace the
stored insertion timestamp. Wall-clock insertion fields alone cannot answer
which historical variant a reader saw.

Add commit history as an opt-in single-writer slice for one release-backed
ingestion route. Assign an immutable version identity and an ordered commit
within one lineage. Preserve the logical release and its accepted variant,
the acquisition reference, and explicit supersession evidence. Publish a
version only when its rows and provenance are committed together. A retry can
reuse its accepted application identity. A rollback exposes no new version.
Reuse the bounded archive for frozen legacy baselines.

```python
versions = history.list_versions(start=..., end=...)
with history.open_version(versions[0].version_id) as pit:
    old = pit.select_slices(requests)
# The history reader attaches the resolved version to selection results.
```

The first recorded-history gate uses exact committed IDs and sequence order.
Resolver by wall-clock timestamp requires evidence of when a version became
visible. Acquisition time, a writer's pre-commit timestamp, and a receipt
recorded after commit have different guarantees. A wait for that evidence
does not block reading explicit commit IDs or retained pins. After proving
visibility, expose a documented time-selection policy with explicit unknown
coverage and no fallback before the first provable baseline. A mixed-version
decision schedule can resolve each version and group requests by version
before using the same batch reader.

## Worked acceptance examples

March, April, and May observations are available along three monthly cutoffs.
These numbers are synthetic.

| Period | Apr 10 at 00:00 UTC | May 10 at 00:00 UTC | Jun 10 at 00:00 UTC |
| --- | ---: | ---: | ---: |
| March | 100 | 102 | 102 |
| April | unavailable | 105 | 106 |
| May | unavailable | unavailable | 109 |

- The May 10 vertical snapshot selects March 102 and April 105. The March
  horizontal path selects 100, 102, 102. The release path contains two
  releases, and the ten-day-after-month-end diagonal selects 100, 105, 109.
  Verify equality of selected keys, clocks and values wherever shapes intersect.
- An accepted July correction changes March's May vintage to 102.5. Keep
  exactly the same observation and availability cutoff. The original pin
  still selects 102, and the corrected recorded version selects 102.5.
  A failed write and a duplicate retry cannot silently choose another variant.
- Prove the January start-anchor observation survives both the single-cutoff
  panel and tape. Compare both modes of the cutoff boundary with exact and
  off-grid timestamp fixtures. Exercise missing release ranks, explicit
  missing or withdrawn values, empty bounded slices, and unknown coverage.
- For Currency Factors, keep the signal cutoff distinct from the formation
  timestamp and apply observation-age limits before using a score. For a
  nowcast experiment, keep feature cutoff, fit cutoff, and label maturity
  separately recorded. Compare both downstream selections to an independent
  brute-force selector and their current serial reads on identical pins.

## Delivery and review

Deliver policy parity first, then batch retrieval and the shape constructors.
The alignment fix and recorded-version work have separate gates. Preserve
existing callers and compatibility choices during migration. Document precise
behavior changes and keep the selection kernel shared by single and batched
paths where the contracts agree.

Benchmark matched narrow currency-score and wider nowcast windows. Compare
values, source identities, release clocks, missing states, repeated request
IDs versus repeated cutoffs, and staleness before measuring speed. Reject
duplicate request IDs. Report cold and warm elapsed time, peak memory, and
store size separately. Set an optimization target from the measured serial
baseline. Validate explicit pins offline and test an installed wheel after
adding the public API.

Review each implementation for correctness and for refactoring and abstraction.
Each ticket closes after its tests, documented behavior, reviews and verified
merge. The wave closes when an installed consumer reproduces a pinned slice
and a late correction changes only the version that accepts it. Tagging and
publishing 1.0, broader checkpointing, and changing the storage engine are
separate work.
