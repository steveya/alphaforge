# ALP-55 installed release acceptance

## Candidate and benchmark

The initial rehearsal used the wheel from Alphaforge commit
`238e10ba64a05a998a6ce92f7664878353deebb5` with SHA-256
`506e8371c55f149ab64063c7897b87516f261875e5672cd8b253d68045bee608`.
Both distribution hashes matched the Actions artifact manifest. This
was a pretag build, `0.1.0.post1.dev14`. The same gate can run against
a tagged candidate after verifying its own source commit and hashes.
[Candidate Actions run](https://github.com/steveya/alphaforge/actions/runs/48098912474).

The final reviewed candidate at commit
`037790fb2935b790e4ad27d1e3540d895ebf1260` passed all seven
CI checks. The downloaded wheel and source archive matched the Actions
checksums. The wheel SHA-256 was
`7f29b0fe3027cc459871513f266573317d6d094899f50de7f27e9e5ff00920f6`.
The exact wheel passed the nowcast replay, 0.1.0 store upgrade, and all four
consumer test slices. The original and replayed exports also matched all
three Parquet file digests in that run.
[Final candidate Actions run](https://github.com/steveya/alphaforge/actions/runs/48102200143) ·
[Acceptance PR #38](https://github.com/steveya/alphaforge/pull/38).

The installed nowcast benchmark exported two vintages, eight raw rows,
and four transformed rows. The first rehearsal corrected the expected
transformed row count from eight to four because a one-period transform
has no output at the first observation. The predeclared cutoffs, values,
correction, fitted means, and exact comparison rule stayed the same.
Original raw values, selected releases, output schema, and fitted mean
replayed exactly after the same-release correction, with network calls
blocked. The current build saw the correction. Missing-pin lookup failed
before benchmark output. The rehearsal used synthetic source responses and
no live provider data. [Benchmark specification](../../docs/guides/pit-release-acceptance.md).

A verified `v0.1.0` wheel seeded the upgrade store. The candidate reopened
those files on DuckDB 1.4.4, matched both historical releases at their
cutoffs, validated the old cache payload against its receipt, and recovered
the old state bytes. The bounded baseline pin preserved the original
history and carried forward its unknown acquisition lineage.
[Release assets](https://github.com/steveya/alphaforge/releases/tag/v0.1.0).

## Consumer resolution

Each declared install used an isolated Python 3.12 environment and
`pip install --report` from the exact consumer Git revision. All four
declared and candidate environments passed `pip check`. Candidate runs
used installed packages and representative tests from archived source
trees at the same Git revisions.

| Consumer | Tested consumer commit | Declared Alphaforge commit | Tests passed on declared and candidate installs |
| --- | --- | --- | --- |
| nowcast-data | `17e48d3820f66891ec2afa9547d5e415ec92d554` | `4ccea3665bd12ab82ad7313823c86a8a28ce8e62` | 24 each |
| positioning | `db5ac4c00b653e579a93bfbeffe9e7be850512ff` | `114554e60372da9cedf63767a14661afff3e1aa2` | 27 each |
| backtester | `2d0e215966e47b1d97d1493466de9b7af76c2eea` | `aa48238d149b0fbe919091958d6996dbb06f26bb` | 31 each |
| volatility-forecast | `0deb22c986ddd4e688b0f187f6fa492b37e0dba9` | `b164e1b6417938fa395a7bcd0b10a46b54649d38` under the legacy distribution name | 11 each |

Positioning's declared resolution installed backtester at
`002b23a93932f02a6d43928cac2f3fc51826f23e` alongside its own Alphaforge pin.
The first three candidate environments replaced only Alphaforge after
resolving the declared dependency graph. The volatility candidate run
changed the old distribution requirement to the verified wheel in an
isolated source copy, removed the installed legacy distribution, then
installed the staged consumer with normal dependency resolution. Both
volatility runs used pandas below 3 as specified by its requirements
file. Checked-in downstream dependency manifests were untouched.

| Consumer | Test files, relative to `tests/` |
| --- | --- |
| nowcast-data | `test_benchmark_pit_builder_e2e.py`, `test_alphaforge_ref_period.py`, `test_pit_list_observations_asof.py`, `test_vintage_logic.py` |
| positioning | `test_data_context.py`, `test_cot_pit.py`, `test_dtcc_pit.py`, `test_signal_context.py`, `test_backtest.py` |
| backtester | `test_runner.py`, `test_execution.py`, `test_signed_units.py`, `test_walkforward.py` |
| volatility-forecast | `test_pipeline_helpers.py`, `test_pipeline_end_to_end.py`, `test_feature_target_alignment.py`, `test_multilag_alignment.py`, `test_yz_and_intraday.py` |

## Compatibility disposition

The audit inspected Python source, tests, examples, and notebook text
at the four recorded revisions. The candidate preserves these surfaces.
The queued cleanup tickets own any migration or removal.

| Ticket | Evidence and next migration boundary |
| --- | --- |
| ALP-23 | The four commits showed no direct imports of the two old temporal modules. Keep the compatibility paths until the separate removal checks cover old imports and canonical time APIs. |
| ALP-24 | The named commits showed no direct use of the bridge class. Nowcast still exports and uses the legacy `FREDALFREDAdapter` in `nowcast_data/pit/adapters/fred.py` and `nowcast_data/pit/api.py`. Positioning's COT and DTCC adapters subclass `PITAdapter` and are used by its archiver. Verify migration of those legacy PIT adapter callers before retiring the bridge. |
| ALP-25 | Volatility uses `DataContext.sources` in `volatility_forecast/pipeline.py` and `fetch_panel` in `volatility_forecast/market_data.py`. Retire these only after the loading paths migrate and the feature/target checks pass. |
| ALP-26 | Positioning writes with the explicit `"coerce"` policy, and the named consumers showed no direct boolean PIT upsert calls. The library's own ingestion and compatibility tests still exercise booleans. Migrate remaining callers before changing the public policy type. |
| ALP-27 | The named commits showed no direct use of the two old ref-method names. Alphaforge's typed queries and legacy adapter layer share those implementations. The cleanup must preserve their behavior through the typed and adapter entry points. |

The 1.0 gate uses `DataContext.from_adapters` and `load` for acquisition,
`ingest_fetch_result` for explicit release-backed ingestion, typed ref queries
for point-in-time reads, and `DatasetReplayStore` for bounded local replay.
[Data sources](../../docs/guides/data-sources.md) ·
[PIT contract](../../docs/guides/pit-api-contract.md) ·
[Dataset replay](../../docs/guides/pit-dataset-replay.md).
