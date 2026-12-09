# Point-in-time slice selection

Status: complete. Last synced with Linear on 2026-12-08.
[ALP-61](https://linear.app/quant-macro/issue/ALP-61/pit-slices-select-and-replay-observation-vintage-and-recorded-time) · [ALP-69](https://linear.app/quant-macro/issue/ALP-69/pit-recorded-history-verify-reader-visible-wall-clock-cutoffs).

This is the API design for selecting histories, revision paths, and
decision-specific feature windows from Alphaforge. Existing snapshot, tape,
and replay APIs are the implementation base. The goal is a common information
set for strategy experiments, with enough lineage to explain why a value, a
missing observation, or a revised result was selected.

## Coordinates and selection order

Use three independent coordinates for a series. Select an observation instant
or reference period, apply an effective availability cutoff, and resolve the
recorded store state from which revisions are eligible. Within that state,
filter releases by the cutoff and group them by exact observation. For an
all-observations request, apply the release rule to each group. For a
newest-observation request, choose the newest group with an eligible event
and apply the rule to that group.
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

## Retrieval API

The batch reads one store state and reuses `SnapshotSeriesSpec` for series
identity, reference-period bounds, anchor, and release policy.

```python
@dataclass(frozen=True)
class PITCutoff:
    at: pd.Timestamp
    boundary: Literal["inclusive", "exclusive"] = "inclusive"

@dataclass(frozen=True)
class PITObservationBounds:
    start: pd.Timestamp
    end: pd.Timestamp

@dataclass(frozen=True, kw_only=True)
class PITSelectionRequest:
    request_id: str
    series: SnapshotSeriesSpec
    cutoff: PITCutoff
    observation_bounds: PITObservationBounds | None = None
    observations: Literal["all", "latest_observation"] = "all"

@dataclass(frozen=True)
class PITSelectionResult:
    rows: pd.DataFrame
    requests: pd.DataFrame
    pit_pin: str | None = None
    recorded_version: RecordedStoreVersion | None = None

class PITAccessor:
    def select_slices(
        self, requests: Sequence[PITSelectionRequest]
    ) -> PITSelectionResult: ...

class DatasetReplayStore:
    def select_slices(
        self, pin: str, requests: Sequence[PITSelectionRequest]
    ) -> PITSelectionResult: ...
```

Recorded history reads attach the verified commit identity as `recorded_version`.

Each request has one series and a unique caller-supplied ID. Cutoffs may repeat
or come in any order. Multiple series for the same decision can use distinct
request IDs mapped to that decision. Return request order, then ascending
observation order within each request. Reject duplicate IDs before reading.
An empty batch returns typed empty tables.

- Supply `PITObservationBounds` with inclusive UTC `start` and `end`, or
  inclusive `start_ref` and `end_ref` in `series`. Both bounds are required
  for this API. An exact observation repeats the same bound. Reject mixed
  reference and instant bounds.
  Resolve references with the declared frequency and start or end anchor.
  Keep the source observation identity when a presentation layer relabels periods.
  Reject missing timestamps and reversed bounds. For microsecond storage,
  round the inclusive observation lower bound up and the upper bound down.
- Require a timezone-aware `PITCutoff.at` and normalize to UTC. Inclusive
  means the release at the cutoff is eligible. Exclusive supports pre-event
  reads. Compare against the actual stored precision. With microsecond
  storage, compare inclusive to the floor using `<=` and exclusive to the ceil
  using `<`. Never approximate the boundary by subtracting an arbitrary epsilon.
- Resolve a single committed read view per call, even if execution batches
  requests internally. Use a committed reader that excludes uncommitted
  caller writes. An unpinned result has no pin or version identity.
  The archive method reports the exact verified `pit_pin`. It fails before reading
  results if the pin is missing, altered, or the requested series, observation
  bounds, or upper cutoff exceed the pin's declared scope. A pin describes
  the frozen recorded rows, including gaps. Coverage claims about the
  provider require additional evidence.
- `rows` is the long result. Include request ID, series key, requested cutoff
  and cutoff boundary, `source_obs_date`, `source_asof_utc`, revision ID,
  value, and stored source lineage. Read raw release and receipt evidence
  from the same view as the value. Preserve absent evidence as unknown.
  A selected missing value is a row with its original release identity.
- `requests` has one row per request with its normalized bounds, selected row
  count, outcome, and coverage evidence. A newest-observation request also
  reports its candidate observation when there is an eligible group. Use
  `matched` for selected rows, `no_match` for no eligible selection, and
  `rank_unavailable` for an exact or newest observation with eligible
  events below the requested rank. A range with no result has no synthetic
  observation row. Dense panels should enumerate exact observations and
  join the results by request ID. Report absence in the recorded scope.
  Reserve claims about a missing provider release for verified source coverage.

For the new selection path, `first` and `rank` count recorded release events
including explicit missing events. A requested rank that has yet to appear is
unavailable. `latest_observation` names the newest observation that has an
eligible event, even if its requested rank is unavailable or its selected value
is missing. Falling back to an older period with that rank requires an explicit
all-observations selection and reduction. Label ranking over non-null values
and the old frozen resolver's capped fallback remain separately named
behaviors. A recorded first or third event qualifies as the provider's official
first or third print only with complete early-history evidence. A same-release
correction occupies the same logical release position at different recorded
versions. Detect collisions between distinct logical events at the supported
ingestion boundary, before upsert can erase the distinction. Claims of
provider rank on old data require separately retained identity evidence.

The existing horizon is a bound relative to the stored observation anchor.
For new maturity selections, require an explicit anchor and an offset type.
The first constructor uses resolved UTC anchor timestamps. The caller derives
them from reference-period ends or evidenced release events. A first-release
anchor requires a release path with evidence for the first event. The first
offset form is an elapsed `Timedelta`. For session offsets, callers supply the
resolved decisions from a named calendar and explicit decision clock. Pin the
anchor evidence, calendar policy, and resolved cutoffs in the recipe.
Release-rank selection and fixed elapsed maturity may form different diagonals.

## Slice construction and alignment

The convenience constructors compile grids into `PITSelectionRequest`
sequences without performing IO.

```python
def snapshot_requests(
    series: SnapshotSeriesSpec,
    cutoffs: Sequence[PITCutoff],
    *,
    observation_bounds: PITObservationBounds | None = None,
) -> tuple[PITSelectionRequest, ...]: ...

def observation_history_requests(
    series: SnapshotSeriesSpec,
    observation: RefPeriod | pd.Timestamp,
    cutoffs: Sequence[PITCutoff],
) -> tuple[PITSelectionRequest, ...]: ...

def maturity_requests(
    series: SnapshotSeriesSpec,
    anchors: Sequence[tuple[RefPeriod | pd.Timestamp, pd.Timestamp]],
    offsets: Sequence[pd.Timedelta],
    *,
    boundary: Literal["inclusive", "exclusive"] = "inclusive",
) -> tuple[PITSelectionRequest, ...]: ...
```

The snapshot constructor schedules one bounded request per cutoff. A maturity
band adds each offset to its resolved anchor timestamp and preserves the
chosen boundary in each resulting cutoff. A continuous interval of release
events uses the release-path API. A decision-specific query can construct
requests directly, for example with a cutoff derived from the prior session
close and an observation window bounded by a maximum age.

The snapshot constructor uses the same choice of bound forms as a batch
request. The observation history and maturity constructors require a series
template with neither reference endpoint set and derive exact bounds from
each supplied observation. For a `RefPeriod`, set both reference endpoints to
that period. For a timestamp, use the same instant at both ends of
`PITObservationBounds`. Keep the template's series identity, anchor, frequency,
and release policy. Reject conflicting or partial bounds during construction.

Each constructor assigns request IDs deterministically in construction order,
unique within the returned tuple even if cutoffs or offsets repeat. When
combining tuples, assign unique IDs across the batch. Callers can also build
requests directly with their decision IDs. The reader preserves submitted IDs.

Keep alignment separate from revision eligibility. For decision-time data,
establish eligibility at each destination's cutoff and recorded version
before carrying any value. A later-created snapshot aligned onto earlier
dates represents history visible at that snapshot's cutoff. Preserve that
cutoff in the output. Apply freshness limits against a named clock, either
the selected source observation or the effective release. A limit flags a
selected row stale without falling back to another release. Backward alignment
of eligible rows carries the full source identity, value, release clock, and
status. A strict path preserves an explicit missing state. Legacy imputation
choices remain explicit and carry the identity of the contributing row.
Test off-grid observations, exact tolerance boundaries, explicit nulls, and
a late revision or correction between destination decisions.

## Recorded store history

Use the existing archive for bounded frozen states. An acquisition receipt
can predate acceptance, a writer can roll back, and an upsert can replace the
stored insertion timestamp. Wall-clock insertion fields alone cannot answer
which historical variant a reader saw.

Commit history is an opt-in single-writer path for exact-timestamp,
single-series release acquisitions. Each commit has an immutable version ID
and a sequence within one lineage. Preserve the logical release and its accepted variant,
the acquisition reference, and explicit supersession evidence. Publish a
version only when its rows and provenance are committed together. A retry can
reuse its accepted application identity. A rollback exposes no new version.
Reuse the bounded archive for frozen legacy baselines.

```python
versions = history.list_versions(start_sequence=..., end_sequence=...)
old = history.select_slices(versions[0].version_id, requests)
```

`RecordedStoreVersion` carries a lineage ID, an opaque version ID, and
commit sequence. It is distinct from a bounded archive digest. The history
reader owns the selection over the resolved state and attaches the verified
`recorded_version`. It applies the same bounds and unavailable-version checks
as archive selection. A disposable accessor returned by `open_pit` can be
written to, so a later read through it does not certify the original pin.
The version-owning methods return verified provenance with the read itself.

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
- Give February three eligible releases and March one. A newest-period
  request for rank three identifies March and returns `rank_unavailable`.
  An all-periods request for that rank can still return February.
- For Currency Factors, keep the signal cutoff distinct from the formation
  timestamp and apply observation-age limits before using a score. For a
  nowcast experiment, keep feature cutoff, fit cutoff, and label maturity
  separately recorded. Compare both downstream selections to an independent
  brute-force selector and their current serial reads on identical pins.

## Implementation order

Linear is the source of truth. Pick the earliest unfinished ticket with
satisfied blockers. The independent alignment slice can proceed alongside
policy work. ALP-54 remains linked to its original release parent and
provides the shared reader for this wave. The first recorded-history
writer can be designed on the existing identity and replay contracts.
Its verified selection wrapper requires ALP-54.

| Order | Ticket | Scope | State | Hard prerequisites |
| --- | --- | --- | --- | --- |
| 1 | [ALP-63](https://linear.app/quant-macro/issue/ALP-63/pit-slice-semantics-reconcile-observation-anchors-and-release) | Shared observation bounds, release policy, and exact clock boundaries | Done | ALP-50 |
| 2 | [ALP-62](https://linear.app/quant-macro/issue/ALP-62/pit-alignment-preserve-source-identity-missing-states-and-freshness) | Alignment with complete source identity, missing states, and freshness | Done | ALP-50 |
| 3 | [ALP-54](https://linear.app/quant-macro/issue/ALP-54/pit-retrieval-batch-per-decision-cutoffs-with-measured-downstream) | Single-state and archive batch with matched downstream benchmarks | Done | ALP-50, ALP-63 |
| 4 | [ALP-65](https://linear.app/quant-macro/issue/ALP-65/pit-slice-geometry-construct-snapshot-observation-and-maturity) | Pure geometry constructors and installed consumer parity | Done | ALP-54 |
| 5 | [ALP-64](https://linear.app/quant-macro/issue/ALP-64/pit-recorded-history-resolve-immutable-committed-release-variants) | Bounded committed version history and version-owning selection | Done | ALP-50, ALP-51, ALP-54 |

The pin and identity prerequisites are Done. Verify current Linear states
before picking up a slice. The 1.0 release publication is an independent
queue. [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) · [ALP-51](https://linear.app/quant-macro/issue/ALP-51/dataset-replay-build-from-pinned-inputs-and-immutable-transformation) · [ALP-60](https://linear.app/quant-macro/issue/ALP-60/release-10-publish-the-verified-alphaforge-wheel-and-source-archive).

## Delivery and review

ALP-63 delivered shared reference bounds for panels and tapes, and tested
exact UTC cutoff boundaries, recorded ranks, and newest-observation precedence.
The tests cover month-start and quarter-start dates and preserve the legacy
frozen and target policies. Both independent reviews and the installed-wheel
slice tests passed. [PR #46](https://github.com/steveya/alphaforge/pull/46).

ALP-62 delivered strict alignment with source identity and repaired the
legacy off-grid fill. [PR #49](https://github.com/steveya/alphaforge/pull/49).

ALP-54 delivered the single-state batch and archive wrapper. Both independent
reviews verified that the committed reader resolves the caller's catalog and
schema for selection and pin capture. The installed-wheel tests covered
batch selection and archived replay. Shape constructors can now compile
requests for the batch, including explicit observation-age bounds for Currency
Factors. [PR #50](https://github.com/steveya/alphaforge/pull/50).

ALP-65 delivered the three slice constructors. The installed workflow test
verifies matching cells across shapes and distinct forecast, fit, and
label clocks against a retained pin. [PR #52](https://github.com/steveya/alphaforge/pull/52).

ALP-64 delivered exact committed-version selection for an adopted local
lineage. The final review verified competing writers, interrupted commits,
older receipt overlap, and full predecessor verification. The installed
workflow queries the same cutoff against original and corrected commits.
[PR #53](https://github.com/steveya/alphaforge/pull/53).

The synthetic benchmark compares the Currency Factors last-observation read
with a wider nowcast monthly history. The comparison hashes request IDs,
series, raw observation dates, release timestamps, and values. Hashes and row
counts matched on both workloads. The batch target was at most half the
measured serial warm median on each workload.

| Workload | Requests / selected rows | Cold, serial / batch | Warm median, serial / batch | Peak RSS, serial / batch | Store |
| --- | ---: | ---: | ---: | ---: | ---: |
| Currency | 990 / 990 | 0.486 s / 0.052 s | 0.473 s / 0.047 s | 234 MiB / 224 MiB | 2.51 MiB |
| Nowcast | 1,920 / 46,080 | 4.068 s / 0.138 s | 4.096 s / 0.142 s | 225 MiB / 384 MiB | 2.01 MiB |

The run used Python 3.10, pandas 2.3.3, and DuckDB 1.4.4. Cold denotes the
first read after reopening the local store. Each mode ran in a separate
process with three warm repetitions. Peak RSS includes interpreter and fixture
setup. The wide batch traded higher memory for lower elapsed time.
[Benchmark harness](../../benchmarks/pit_slices.py).

Review each implementation for correctness and for refactoring and abstraction.
Each ticket closes after its tests, documented behavior, reviews and verified
merge. The shape ticket owns the installed consumer's pinned slice check.
The history ticket owns isolated reads across accepted versions. Both gates
are required to close the wave. Tagging and
publishing 1.0, broader checkpointing, and changing the storage engine are
separate work.

## Follow-on

ALP-69 is Done. Two independent local reader probes from one recorder session
can verify the same commit on both sides of a UTC cutoff. The resolver leaves
gaps and repeated clock intervals unknown. Verified cutoffs resolve to an
exact version ID for replay. [ALP-69](https://linear.app/quant-macro/issue/ALP-69/pit-recorded-history-verify-reader-visible-wall-clock-cutoffs) · [PR #55](https://github.com/steveya/alphaforge/pull/55).

Mixed-version decision schedules can use those IDs to group requests by
commit. [Reader-observed UTC cutoffs](../../docs/guides/pit-version-identity.md#reader-observed-utc-cutoffs).
