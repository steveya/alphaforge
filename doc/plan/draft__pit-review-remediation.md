# PIT review remediation

Status: Local implementation complete on `codex/pit-review-remediation`;
final integrated validation is recorded below. Changes are uncommitted.
Tracking audit date: 2026-09-11. Live Linear backlog was read; no matching open
issue covered these findings. Automatic approval review rejected issue creation
because it would disclose repository findings externally without explicit user
authorization. This document tracks local work only and does not claim any
Linear status changes.

## Objective and scope

Address the 19 reproduced findings in the September 10 review of `a16099f`,
plus the adjacent dataset join-coverage note. The user explicitly requested
remediation. Defend PIT cutoffs, cached/fresh result equivalence, derived
missingness, training-slice identity, dataset alignment, and CFTC identity and
archive coverage.

No new sources, removal of compatibility shims, unrelated cleanup, commits,
pushes or merges are part of this local implementation. The existing
post-migration queue remains unchanged.

## Ordered review slices

The slices can run in parallel because their implementation ownership does not
overlap. Within each slice, add and run failing regressions before fixing code.
Findings refer to the numbered September review, not invented ticket IDs.

| Order | Slice | Findings | Local state |
| --- | --- | --- | --- |
| 1 | Adapter cache and fetch contracts | 1, 2, 8, 9, 10, 12, 14, 15 | Targeted regressions pass |
| 2 | PIT invalidation, revision history and helper contracts | 3, 13, 18, 19 | Targeted regressions pass |
| 3 | Dataset alignment, fit identity and calendar dates | 4, 5, 7, 11; join note | Targeted regressions pass |
| 4 | CFTC commodity identity and archive coverage | 6, 16, 17 | Targeted regressions pass |

No hard implementation dependencies remain outside this branch. Selection rule:
finish the earliest unresolved finding in the owned slice, then review cross-slice
interactions. Do not pick migration-shim removal tickets as substitute work.

## Validation and closeout

- Reproduce each finding with a meaningful regression, including fresh/cache,
  null-transition/snapshot, and feature/target interactions.
- Run the targeted tests before subsystem and full offline regression suites.
- Run `ruff check .`, `mypy alphaforge`, and `mkdocs build --strict`.
- Update official guides and changelog after implementation tests stabilize.
- Record migration effects and any cache rebuild needs in `migration_note.md`.
- Review the combined diff, record final checks and any remaining limitations.

Local completion means all requested fixes and checks are complete and ready
for review. It is not a claim of a merged change or a completed Linear ticket.
External tracking and landing remain separate from this local handoff.

## Finding disposition

All 19 reviewed findings are addressed in code and regression tests:

| Finding | Correction | Regression coverage |
| --- | --- | --- |
| 1 | FRED snapshot identity and observation bounds | `tests/test_fred_adapter.py` |
| 2 | CFTC/DTCC cutoff enforcement on both cache paths | `tests/test_cftc_dtcc_adapter.py` |
| 3 | Derived null invalidations, including same-vintage replay | `tests/test_pit_invalidation.py` |
| 4 | Session label date and DST-correct exchange times | `tests/test_trading_calendar_dst.py`, `tests/test_intraday_dst_integration.py` |
| 5 | Common feature/target normalization, including mixed labels and closes | `tests/test_dataset_builder_alignment.py`, `tests/contracts/test_volatility_dataset_contract.py` |
| 6 | Specific soybean oil/meal mappings before the broad soybean rule | `tests/public_web/test_cftc_cot.py` |
| 7 | Effective training-slice cache identity; legacy IDs safely miss | `tests/test_materialize.py` |
| 8 | Complete OHLCV acquisitions and projection parity | `tests/test_tiingo_adapter.py` |
| 9 | Explicit acquired intervals; uncovered/default-bound requests refetch | `tests/test_tiingo_adapter.py`, `tests/test_cftc_dtcc_adapter.py` |
| 10 | Transactional observation upserts and overlapping acquisition eviction | `tests/test_cache_layer.py`, `tests/test_tiingo_adapter.py` |
| 11 | Empty feature columns and feature-count metadata preserved | `tests/test_dataset_builder_alignment.py` |
| 12 | UTC-aware `as_timeseries` cutoff comparison | `tests/test_data_types.py`, `tests/test_cftc_dtcc_adapter.py` |
| 13 | UTC vintage normalization for date/datetime/Timestamp inputs | `tests/test_pit_panel_builder.py` |
| 14 | Latest-row extraction preserves null revisions | `tests/test_data_types.py` |
| 15 | DTCC source lineage survives cache hits | `tests/test_cftc_dtcc_adapter.py` |
| 16 | Interior and open-ended swaps archive years retained | `tests/public_web/test_cftc_swaps_weekly.py` |
| 17 | CoT archive selection accounts for publication lag across years | `tests/public_web/test_cftc_cot.py` |
| 18 | Revision calculations retain pre-watermark history on both engines | `tests/test_pit_pipelines.py`, `tests/test_pit_invalidation.py` |
| 19 | Optional batch method falls back after `NotImplementedError` | `tests/test_pit_target.py` |

The adjacent join note is also addressed: feature families compose before grid
expansion, with an explicit inner/outer regression. Cross-review added coverage
for legacy fit-cache reuse, mixed daily timestamps, empty-dataset metadata,
same-event PIT corrections, and stale acquisition payloads after low-level or
bulk/entity refreshes. All were reproduced before the corresponding fixes.

Fixture HTTP tests now use `tmp_path`, allowing ordinary offline pytest runs
without default-home-cache overrides. No production HTTP behavior changed.

## Migration and residual limits

Final integrated validation on 2026-09-11:

- `pytest -m 'not network' --disable-warnings`: **566 passed**, eight network
  cases deselected, 30 warnings, 24.68 seconds. Intentional derived nulls exercise
  the existing typed permissive-ingestion warnings.
- `ruff check .`: passed.
- `mypy alphaforge`: passed, 147 source files.
- `mkdocs build --strict`: passed; output directed to a temporary directory.
- PIT docs/changelog synchronization guard: passed.
- `python -m benchmarks.pit`: passed, 240 rows, five iterations; median reference
  snapshot 5.592 ms and long panel 11.053 ms. These are local smoke measurements,
  not a comparison against a performance baseline.
- `git diff --check`: passed.

See `migration_note.md`, the PIT migration guide, and the data-source/dataset
guides for upgrade behavior. Legacy adapter and feature cache entries refetch or
recompute. Previously persisted derived histories, misidentified commodity rows
and dependent datasets require explicit rebuilding over the affected ranges;
these files are not rewritten automatically by upgrading the library.

Live network services were not validated. The calendar remains a minimal
business-day calendar without exchange holiday or early-close schedules.
Revision-path operations retain their experimental opt-in. Strict raw PIT
ingestion is unchanged; intentional derived null revisions use the existing
permissive materialization policy.

## Parser, loader and data-contract follow-up — 2026-12-07

The follow-up checked the working tree against provider formats, available
publication evidence, declared adapter results, historical cache reuse, and
consumer entry points. Three independent passes covered archive and document
loaders, registry-backed APIs and PIT providers, and the canonical adapter and
First Rate paths. The integration pass checked the changed boundaries together.

| Boundary | Reproduced defects and verification |
| --- | --- |
| Raw rows and artifacts | Mixed dates and offsets, overlapping aliases, truncated archive coverage, discarded ZIP members, collapsed identifiers, wrong provider table selectors and monetary units. Source fixtures check local parsing, observation bounds and availability. |
| Adapter and cache | Unrequested or missing projected fields, UTC-day cutoff mismatches, false coverage from truncated cache bounds and DTCC results that varied with cache order. Fresh, cached and historical results use the same declared projections and the same cutoff-specific aggregate. |
| Legacy and durable PIT | Known future releases could survive panel filtering or obtain an earlier availability through storage. Tests cover legacy panels, normalized identity validation, release evidence, lower bounds and persistence through `ingest_fetch_result`. |
| First Rate | Broken local DST grids, ignored source timezone, malformed bars, empty artifact schemas, roll rewind and interrupted multi-file publication. Regressions cover ingestion, catalog and adapter reads, and publication recovery. |

The official guides record the cache and data rebuilds needed for affected
persisted outputs. Latest-only exports have conservative retrieval-time
availability. The CFTC swaps loader accepts documented flattened exports and
reports official report-page-only discovery as unsupported. CoT retains the
modeled publication-date convention. Eurex requires a configured normalized
reference export for the existing contract identity.

Final integration verified 810 tests on Python 3.10 with pandas 2 and DuckDB 1,
and 804 tests on Python 3.12 with pandas 3 and DuckDB 2. The shared connections
and FRED fresh/cache dtype checks cover failures reproduced in the newer stack.
Eight opt-in network tests were deselected in both runs. Four downstream
nowcast observation tests, the PIT benchmark smoke run, and clean-wheel
adapter and ingestion imports also passed.
