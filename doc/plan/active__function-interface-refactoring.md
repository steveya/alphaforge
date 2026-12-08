# Alphaforge function signature review

Status: active. Last synced with Linear on 2026-12-07. Signature baseline
`be3716d`. The next actionable ticket is ALP-67.

## Baseline

The audit counted explicit `def` and `async def` signatures in the tracked
library, benchmarks, examples, scripts, and tests. It counted positional-only,
positional-or-keyword, and keyword-only parameters. Implicit method receivers
`self` and `cls` were excluded. A required input has no default. A
positional-capable input can be supplied without naming it at the call site.

| Scope | Explicit definitions | Six or more named inputs |
| --- | ---: | ---: |
| Library (`alphaforge/`) | 1,043 | 79 |
| Benchmarks, examples, scripts, and tests | 1,109 | 0 |

Of the library definitions, 19 take at least nine named inputs, eight take
at least twelve, 17 take at least six required inputs, and six accept at
least six positional inputs. PIT accounts for 39 of the 79 and data modules
account for 32.

The count excludes variadic slots, used in 23 library definitions, and
signatures generated or inherited without a local definition. Inspect these
separately where callers use them. For example, `Query` has nine constructor
inputs and `SnapshotSeriesSpec` has seven. `AcquisitionManifest` has 23 fields
in its serialized receipt, whose field count serves a different purpose
from the manifest builder's interface.

## Review rule and priorities

Review six or more named inputs in new or expanded signatures. Look for
required inputs that always travel together, duplicated fields already owned by
a domain object, optional flags that encode different operations, and same-type
positional values callers could swap. Keep compatible public entry points and
state why a wide interface earns its place. Use the existing domain type or
introduce a small typed value only when its fields have a common meaning or
validation rule. Follow the caller through any new constructor to check that
the change removes duplicated decisions or makes a valid call easier to build.

Run this advisory inventory over the relevant files or the entire package.
Ruff 0.14.11 reported the same 79 definitions over `alphaforge` at the
baseline. Inspect generated constructors and forwarded options by hand.

```sh
ruff check alphaforge --select PLR0913 --config 'lint.pylint.max-args=5' --exit-zero
```

| Candidate | Named / required / positional-capable | Disposition |
| --- | ---: | --- |
| [`_insert_pipeline_run` and `_insert_expression_graph_run`](../../alphaforge/pit/accessor.py) | 16 / 16 / 0 each | Their callers repeat the requested and effective windows, resume lineage, and outcome. Share related values and common normalization while keeping identities and table writes local. |
| [`build_acquisition_manifest`](../../alphaforge/data/acquisition.py) | 17 / 10 / 1 | Reuse request and dataset metadata where available. Keep evidence and serialized receipt fields stable. |
| [`record_adapter_acquisition`](../../alphaforge/data/cache_layer.py) | 11 / 8 / 1 | Reuse the `DatasetContract` already received here instead of forwarding its individual result and availability fields. |
| [`preview_pipeline` and `apply_pipeline`](../../alphaforge/pit/accessor.py) | 13 / 1 / 5 and 12 / 1 / 5 | Revisit forwarding after the run-writer ticket. Preserve the public window and resume semantics. |
| [`DataContext.load`](../../alphaforge/data/context.py) | 12 / 2 / 1 | Keep the convenience method. New consumers with reusable queries can use `fetch(Query(...), policy=...)`, which has four named inputs. |
| [`table_schema` and `event_table_schema`](../../alphaforge/data/public_web/schema_helpers.py) | 11 / 2 / 1 and 10 / 2 / 1 | Keep fine-grained schema fields explicit. Use narrower existing helpers where their defaults match the schema. |
| [`melt_to_pit_format`](../../alphaforge/data/transforms/utils.py) | 7 / 7 / 7 | Both provider transform callers name all seven inputs. Defer changes until there is a clear benefit at those call sites. |

In the [PIT slice design](active__pit-slice-selection.md), availability time
and its boundary travel together as `PITCutoff`. `PITObservationBounds`
owns both ends of an instant range. Anchored reference bounds stay on the
existing `SnapshotSeriesSpec`. The resulting request has five named inputs
and the batch reader takes a single request collection.

## Implementation order

Pick the earliest unfinished ticket with satisfied prerequisites. The
run-writer slice goes first because the three call sites share a failure
invariant. Include the release-anchored GDP wrapper, which uses the graph
writer directly. The acquisition slice spans more source paths and needs
receipt parity across each retained format. Both slices are maintenance work
with no dependency on PIT slice delivery or release publication.

| Order | Ticket | Scope | State | Hard prerequisites |
| --- | --- | --- | --- | --- |
| 1 | [ALP-68](https://linear.app/quant-macro/issue/ALP-68/pit-execution-consolidate-pipeline-and-expression-graph-run-metadata) | Group PIT pipeline and graph run writer inputs | Done | None outstanding |
| 2 | [ALP-67](https://linear.app/quant-macro/issue/ALP-67/pit-acquisition-group-receipt-inputs-and-reuse-dataset-contracts) | Group receipt evidence and reuse dataset contracts | In Progress | None outstanding |

ALP-68 reduced each private writer from 16 inputs to six. Both independent
reviews passed after the retry tests began checking stored output watermarks
and row counts for all three callers. [PR #42](https://github.com/steveya/alphaforge/pull/42).

Review each change for correctness and refactoring and abstraction before
merging. For run metadata, compare run history, rollback, retry, resume and
existing database reads for both writers and preserve the GDP wrapper's
publication failure and retry check. For receipts, characterize typed
metadata, serialized fields, persisted payload bytes and hashes, source
coverage, and old record readback on representative paths. Verify the intended
callers benefit from the narrower interfaces and check existing compatibility
entry points. Close each ticket after those checks and verified merge, then
sync its row with Linear. Reassess the public wrappers and other wide
signatures when caller evidence warrants another slice.
