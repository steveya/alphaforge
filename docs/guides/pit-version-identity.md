# PIT availability and version identity

This is the 1.0 design contract for versioned inputs. Alphaforge 0.1 already
implements availability cutoffs, acquisition receipts, and mutable PIT
upserts. Bounded recorded row snapshots and fitted state can now be retained
and resolved by [pinned dataset replay](pit-dataset-replay.md). The golden
scenarios below specify the wider versioning contract. The initial recorded
history path supports exact committed IDs for a bounded local DuckDB lineage.

## Time and identity

| Concept | What it identifies |
| --- | --- |
| Observation | An event instant, an exchange session label, or the reference period the value describes. A reference period may have an explicit observation-date anchor. |
| Provider availability | The release instant or date evidenced by the provider. Preserve the raw value, basis, and precision, including when the release is unknown. |
| Effective availability | The instant at which the row becomes eligible under the declared policy. This is the stored `asof_utc` for durable PIT revisions. |
| Acquisition | A successful fetch, decode, or publication at a named payload boundary. Record its acquisition ID, clock, content digest, and actual coverage. |
| Recorded store version | One committed state of a store lineage, with its accepted rows, lineage and acquisition references. It establishes which versions of values the reader can see. |
| Decision cutoff | The inclusive availability bound applied to the selected state. Different states can give different answers at the same cutoff. |

Use the existing manifest v1 identity `(source, dataset, configured_source_id)`
to scope a provider dataset. Within that scope, preserve the upstream entity
and measure identity. A durable `series_key` mapping must distinguish scopes
and series that would otherwise collide. A runtime adapter registration
alias and cache namespace are useful routing and provenance fields. Preserve
the opaque configured dataset ID on the receipt. Some current adapters
derive it from a namespace, which can be instance-local. Establish
configuration equivalence with stable configuration evidence or an
explicit verified mapping when changing registrations. A matching alias
or reused namespace alone cannot establish equivalent settings.

The acquisition ID identifies the event. The digest identifies the exact
bytes at the declared boundary, such as HTTP response bytes or normalized
Parquet. Two acquisitions can have equal digests, coverage, or clocks and
still have different IDs. Cache hits for one acquisition reuse its receipt.
Record the parser and schema versions and the requested and observed
coverage. Replaying a request requires evidence of the selected slice,
including empty results and any known gaps. Observed extrema alone leave
coverage between them unspecified. [Acquisition manifests](data-sources.md#acquisition-manifests).

## Availability and observation kinds

- For timestamp precision, compare the timezone-aware release instant in
  UTC. Durable PIT writes require observation and release instants
  representable in microseconds. A row is eligible at the exact instant.
- For a declared UTC release date, preserve the original label. The
  existing explicit `date_availability="next_day"` policy makes complete
  release-backed revisions eligible at the following UTC midnight.
  Without that policy, ingestion rejects date-only revisions. A
  selected date-precision snapshot represents its requested UTC date
  and remains a snapshot when consumed or pinned.
- Keep unknown release availability explicit. An HTTP retrieval time
  describes when that acquisition observed its payload. A view may use a
  declared retrieval-based policy, with that basis preserved. Strict
  provider-release ingestion requires complete release-backed revisions.
- Interpret observation keys by their declared kind. A session label is a
  local calendar date plus calendar identity. A reference period retains
  frequency and period identity, with an explicit anchor when stored as
  an observation date. An event or exchange close is a timezone-aware
  instant. A printed midnight may be any of these representations.
  Capture the calendar and anchor policy with any pinned transformation.

Within a configured dataset and series, a logical release is identified
by the typed observation key and the provider release key. Preserve the
declared precision and raw UTC instant or UTC date label in that release
key. Include a provider discriminator when the source defines distinct
releases at one clock value. Corrections are variants of that logical
release and have distinct acquisition evidence. Versioned ingestion must
reject an ambiguous projection when distinct
observation or provider release identities would occupy the same durable
key. For example, a release-date label after applying `next_day` can
coincide with an exact provider release instant. Resolve the identities
explicitly before projecting them onto the same `series_key` and
`asof_utc`. This is a requirement for the versioned path.

## What a cutoff and pin select

**Resolve acquisition evidence.** An acquisition pin selects one exact
receipt and bounded verified input, including the digest boundary,
retained payload or normalized artifact, and schema and parser policies.
Another acquisition can have the same bytes and its own provenance. An
acquisition pin alone resolves input evidence. Building a store state from
multiple inputs requires a manifest that records their application order
and supersession decisions. Ambiguous overlaps fail explicitly.

**Query a recorded state.**

1. Resolve the exact recorded version in its store lineage. A version is
   assigned to a successful commit and never reused. Commit order is
   defined within that lineage. Bind the pin to verifiable immutable
   state content, schema, coverage, and provenance. A copy can preserve the
   original version identities when it preserves that state. Divergent
   histories need distinct identities. Readers see one committed state
   throughout the read, including its row-to-acquisition provenance.
2. Resolve the bounded slice with its schema, availability, and calendar
   policies. Store version and acquisition pins supplied together must
   agree on the selected rows and provenance. A mismatch fails before
   using data or requesting a different release.
3. For each observation in scope, select the eligible revision with the
   latest effective availability at or before the decision cutoff, subject
   to the source and view policy. A late acquisition of an older release
   fills an earlier historical interval without overtaking a later eligible
   release.

An unpinned current-state PIT query applies the availability cutoff to
currently retained values. A historical decision cutoff does not establish
which acquisition or store version the caller had seen at the time. Record
that version when making a decision that must be reproducible. Resolution
of a missing pin must fail before using an alternative version or making
a provider request.

### Corrections and retries

Alphaforge 0.1 upserts at `(series_key, obs_date, asof_utc)`. A same-release
correction replaces that row's value and lineage, so an unpinned query can
change at the original cutoff. In the versioned design, the selected commit
determines which accepted correction occupies that release in the view.
Keep the selected acquisition and supersession evidence. Resolve conflicting
variants explicitly under a pinned ingestion policy before committing. The
original release label or instant, basis, precision, and effective
availability remain unchanged for a same-release correction. Acquisition
clocks and content hashes do not establish provider supersession order.

Retrying an accepted application with the same acquisition ID, input slice,
target mapping, policies, and matching evidence is idempotent. A retry
cannot replace an accepted correction with an earlier variant. Conflicting
evidence under the same identity must fail. An explicit application to a
different slice or target has its own identity. Acquiring the same bytes
under a new receipt can change recorded provenance without changing the
selected value. A future checkpoint advances only with its accepted rows,
acquisition references, and committed store version. A rollback publishes
neither the state nor its checkpoint.

## First recoverable version of a legacy store

At adoption, take a consistent snapshot of the currently retained committed
state and preserve it as the initial version. Capture visible rows, lineage,
coverage, schema and policy, and verify the frozen snapshot before
advertising a baseline pin. Preserve missing provenance as unknown. A legacy
store with overwritten rows can start at this baseline. A store-version pin
can reproduce its recorded rows and clocks with those provenance gaps.
An acquisition-backed replay requires its own evidence. Earlier overwritten
values can be reconstructed only from independently retained evidence. If a
required prior version lacks that evidence, fail the historical replay
explicitly. The baseline selects what the store retained at adoption,
including any retroactive corrections.

Restore a verified copy in a separate local store to query a retained
DuckDB image through the current `PITAccessor`, which initializes its schema.

## Exact committed history

Adopt a verified bounded PIT pin with `PITRecordedHistory(path)`. Adoption is
sequence zero and preserves retained legacy rows, gaps, and unknown lineage.
Use a dedicated DuckDB file for each lineage. Each accepted application
writes one bounded snapshot with its provenance and commit identity in one
transaction. Keep the scope small because the first implementation retains a
complete bounded row image per commit.

```python
from alphaforge import PITRecordedHistory

history = PITRecordedHistory("research-history.duckdb")
initial = history.adopt(archive, pit_pin)
accepted = history.apply(acquired_revisions, previous_version=initial.version_id)
before = history.select_slices(initial.version_id, requests)
after = history.select_slices(accepted.version_id, requests)
```

Apply one nonempty series of complete, exact-timestamp release revisions
with one acquisition manifest. A new application names the expected head
commit. Accepting a correction retains the old and new states and uses the
previous commit as supersession evidence. The release clock, source identity,
and provider revision identifier must agree for a replaced row. A legacy row
with unknown release identity can be replayed from the baseline. Replacing
it requires additional identity evidence outside this path. A matching
retry with its original expected predecessor returns the already accepted
commit. Disjoint slices of one receipt can be applied independently.
Overlapping reapplications and reapplications of a receipt already present
at baseline adoption fail explicitly. The adopted pin defines the fixed
series, observation window, and effective release ceiling for that lineage.

Use `list_versions(start_sequence=..., end_sequence=...)` for an inclusive
sequence interval. `select_slices` verifies the exact ID, scope, and chain
back to the adopted baseline, then
returns the identity as `recorded_version`. Save that ID with research
results. A clean reader needs the retained lineage database and the
request, even after the source or original archive becomes unavailable.
Use one writer per lineage. Readers on separate connections in the same
process see committed snapshots. Use a closed copy of the database for
offline replay. The commit sequence gives recorded ordering.

## Reader-observed UTC cutoffs

`PITRecordedHistory.observe_visibility()` opens a fresh DuckDB connection,
verifies the committed head in a read transaction, and records the UTC
clock readings before and after the probe. Its receipt retains the exact
version, reader session, clock bounds, and evidence policy. Recording the
receipt is a separate transaction after the successful probe.

`resolve_visibility(cutoff)` returns a `PITVisibilityResolution` when two
observations from one recorder session agree on the head. The earlier probe
must have finished at or before the cutoff. The later probe must have
started at or after it. A committed head only advances, so the same head on
both sides proves the version at the cutoff. The result contains both
receipts and the verified version. Provider release cutoffs in
`PITSelectionRequest` still govern row eligibility within that version.

```python
resolution = history.resolve_visibility(cutoff)
if resolution is not None:
    selected = history.select_slices(resolution.version.version_id, requests)
```

Use one open `PITRecordedHistory` instance to collect each series of probes.
The policy assumes a stable local system UTC clock throughout each session
and a continuously retained append-only lineage. A detected clock reversal
starts a new session.
A clock-fault receipt invalidates its reader session and marks the repeated
UTC interval unknown across sessions, up through the latest clock sample
already recorded on the lineage. The detecting recorder blocks its own
lookups and retries a pending fault before another probe. Independent readers
see the invalidation when the receipt commits.
A cutoff before the first proven interval, after the last proof, between
different heads, or across a recorder restart without a same-session bracket
returns `None` for unknown. Acquisition timestamps and writer acknowledgments
provide no reader observations. An interrupted write or retry creates no
visibility receipt. A clean reader from a closed database copy verifies the
persisted evidence and the version chain.

## Golden scenarios

For one observation on January 1, 2025, use these timestamped releases.
Times are UTC at 12:00. Source versions are accepted in this order.

| Accepted event | Provider release | Value |
| --- | --- | --- |
| Original acquisition | January 4 | 100 |
| Distinct acquisition of identical bytes | January 4 | 100 |
| Later provider release | January 6 | 110 |
| Late acquisition of an earlier release | January 3 | 90 |
| Same-release correction | January 4 | 105 |
| Same-release correction after baseline adoption | January 4 | 107 |

At the January 4 boundary the original version returns 100. After the older
release arrives, the instant immediately before January 4 at 12:00 returns
90. A legacy baseline frozen after the first correction returns 105 at the
January 4 boundary. The current store after the second correction returns
107 there. Both return 110 at the January 6 boundary. An old version
containing 100 requires evidence retained separately from the adopted
baseline.

For the future resolver, each equal-byte acquisition pin must return its
own provenance. Pairing a store version with an acquisition it does not
use must fail before any fetch. Retrying the original accepted application
after the correction must leave the newer committed value selected.

A synthetic Pacific-time session dated January 2, 2025 closes at
January 3, 00:00 UTC. Its exact close is eligible at that instant. An
unrelated provider release labeled January 3 becomes eligible on January 4
at 00:00 UTC under `next_day`. An export retrieved at the close without
release evidence is ineligible for the strict provider-release view.

The golden tests exercise these availability rules and the current mutable
upsert. They use copies of closed DuckDB files to show the expected answers
for frozen states. They run the current reader on disposable copies of
those images. The scenarios define future resolver acceptance cases.

## Downstream contract

The bounded return panel's `snapshot` identifies the reader's source
version. The reader must verify that identifier and bound the physical
read. Preserve the panel's observed or research-convention availability
basis. Research-convention timing cannot establish provider availability.
[Bounded return panels](return-panel.md).

ALFRED acquisition preserves date precision and reports delivered coverage.
Pinned dataset replay resolves an exact recorded state and its inputs,
policies and fitted transform state. Checkpointing commits with the
accepted acquisition state. Batched cutoff queries share the recorded
version and policies and apply the same selection at each cutoff.
