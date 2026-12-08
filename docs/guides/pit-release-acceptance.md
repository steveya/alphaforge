# Pinned replay and compatibility release gate

The 1.0 acceptance gate starts with a verified Alphaforge candidate wheel and
an installed `nowcast-data` benchmark builder. It verifies the data path used
to build comparable strategy inputs. Keep the tested wheel hash, source commit,
consumer revisions, and acceptance receipt with the release evidence.

## Predeclared benchmark

The gate uses synthetic ALFRED responses for `UNRATE` at monthly frequency and
`GDPC1` at quarterly frequency. The provider dates below are fixture labels.
The observations run from 2024-04-01 through 2024-11-01 inclusive. The provider
vintage bound is 2025-01-10 inclusive. Under the explicit next-UTC-day policy,
the stored release boundaries and benchmark cutoffs are 2024-12-06 and
2025-01-11 at 00:00 UTC.

| Series | Observation labels | Raw values at December cutoff | Raw values at January cutoff | Benchmark transform |
| --- | --- | --- | --- | --- |
| UNRATE | October 1 and November 1, 2024 | 4, 5 | 4, 6 | Monthly first difference, one period |
| GDPC1 | April 1 and July 1, 2024 | 100, 125 | 100, 150 | Quarterly percent change, one period |

The benchmark uses the installed nowcast builder at
`17e48d3820f66891ec2afa9547d5e415ec92d554` with its quarter- and month-end UTC
alignment. Recipe `nowcast-benchmark-replay` version `1` records that consumer
commit and uses the candidate's `diff` and `pct_change` PIT transforms. For
the replay state check, fit a mean of the two monthly observations at the
December cutoff. The original fitted mean is 4.5.

Read back `vintages.parquet`, `data_raw.parquet`, and `data_tf.parquet`.
Expect two ordered vintage dates, eight sorted raw rows, four sorted
transformed rows, and float columns `unrate` and `gdpc1` with their expected
missing cells. Each one-period transform starts at its second observation.
The monthly
difference is 1 at the first cutoff and 2 at the second. The quarterly
percentage changes are 25 and 50. Check availability one microsecond before
each boundary and at the boundary, including the selected provider date
labels and effective instants in the PIT rows.

After pinning, correct the original November UNRATE value from 5 to 5.5 at
the same December release date. A fresh build from current data must see
5.5, a December difference of 1.5, and a newly fitted mean of 4.75. January
continues to select the revision with value 6. The original pin must
reproduce the original values, selected release lineage, schema, row order,
and fitted mean in a fresh store and a new output directory. Compare the
logical tables exactly, including null positions and the timezone. Validate
that the stored fit is reused and unresolved pins fail before the builder runs.

## Installed run

Resolve the upstream consumer's declared dependency in a clean environment
first. Preserve the pip report. Install the verified candidate wheel
into that environment using the release rehearsal procedure. Run the gate
from outside the repository and keep the candidate's verified `SOURCE_COMMIT`
file beside the wheel. Its acquisition requests use provider-shaped
fixtures. The gate blocks network calls during replay.

```bash
python -I /path/to/alphaforge/scripts/check_nowcast_replay.py \
    --wheel /path/to/verified-candidate.whl --evidence-dir ./nowcast-evidence
```

Choose a new evidence directory. It retains the archive, the three builds'
Parquet outputs, and `nowcast-replay.json` with the pin and artifact identities.
Replay reads a separate copy of the archive after closing the live store.

Use one disposable DuckDB store for a 0.1.0-to-candidate upgrade. Seed it
using the verified 0.1.0 wheel and open the same files with the candidate
wheel. Check the old revisions, cache receipt, and fitted state before
freezing a bounded record of the old PIT rows. Use the same DuckDB version
in both environments to isolate the Alphaforge change.

```bash
"$old_env/bin/python" -I /path/to/alphaforge/scripts/check_pit_store_upgrade.py seed ./old-store
"$candidate_env/bin/python" -I /path/to/alphaforge/scripts/check_pit_store_upgrade.py verify ./old-store
```

The compatibility record covers the released dependency declarations and
separate candidate-wheel runs for all four named consumers. Document any
staged dependency migration required to run the candidate. Keep legacy
surfaces in use by supported consumers until the tracked migration is
complete. [Development and release rehearsal](development.md).

## Supported entry points

- Register sources through `DataContext.from_adapters` and acquire bounded
  results through `DataContext.load`. [Data sources](data-sources.md).
- Promote release-backed revisions through `ingest_fetch_result` with the
  declared availability policy. Use typed `snapshot_ref` and `revisions_ref`
  for reference-period queries. [PIT API contract](pit-api-contract.md).
- Record and rebuild bounded inputs through `DatasetReplayStore` and a
  versioned recipe. [Pinned dataset replay](pit-dataset-replay.md).
