# Pinned PIT dataset replay

A historical decision cutoff selects eligible releases within a recorded
state. A same-release correction can change what a current store returns for
that cutoff. Use a dataset pin to rebuild the original inputs and fitted
state for a research run.

## Record and replay

Opt in to retention for data and fitted state you are permitted to retain.
The local archive contains the bounded PIT rows with their original lineage,
the serialized fit, and the reference dataset. Keep the archive and the
dataset pin together.

```python
import pandas as pd

from alphaforge.store.replay import DatasetReplayStore, PITReplayBounds, ReplaySpec

archive = DatasetReplayStore("replay-archive")
bounds = PITReplayBounds(
    ("GDP",),
    pd.Timestamp("2024-09-30", tz="UTC"),
    pd.Timestamp("2024-12-31", tz="UTC"),
    pd.Timestamp("2025-01-25", tz="UTC"),
)
training = PITReplayBounds(
    ("GDP",),
    bounds.start,
    bounds.start,
    pd.Timestamp("2024-11-02", tz="UTC"),
)
spec = ReplaySpec(
    cutoffs=(pd.Timestamp("2025-01-11", tz="UTC"), bounds.through),
    fit=training,
    calendar_policy="UTC GDP reference quarters aligned to quarter end",
    parameters={"series": "GDP"},
)

pit_version = archive.capture_pit(pit, bounds)
dataset_pin, original = archive.record_dataset(pit_version, spec, recipe)

# In another process, use the same version of the recipe.
reader = DatasetReplayStore("replay-archive")
replayed = reader.replay_dataset(dataset_pin, recipe)
metadata = reader.read_manifest(dataset_pin)
```

Pass an existing `PITAccessor` as `pit`. The recipe supplies a name and
version plus two methods:

- `fit(pit, spec)` returns a `FitState` with a caller ID and JSON metadata.
  The supplied PIT store contains only the fit series and inclusive observation
  and availability bounds. Distinct training slices have distinct state pins,
  even when a caller reuses its state ID and the fitted values agree.
- `build(pit, spec, state)` returns an ordered DataFrame with at least one
  column, unique string column names, and a default row index. Use the supplied store and
  apply each recorded decision cutoff when selecting releases. For a nowcast
  panel, `PITAccessor.build_snapshot_panel_long` can retain
  `source_obs_date` and `source_asof_utc` alongside the features. Put those
  columns and the decision cutoff in the output to verify release parity.
  Record the calendar and reference-period alignment and version any code
  that changes how they are applied.

The [nowcast replay contract tests](https://github.com/steveya/alphaforge/blob/main/tests/contracts/test_dataset_replay.py)
show a GDP panel from synthetic ALFRED periods. The tests compare the
selected releases and mean-centered values before and after a same-release
correction. For a stateless recipe, return `FitState("stateless", {})`.
The replay passes the retained state directly to the recipe and runs the
build in a fresh DuckDB store. `archive.open_pit(pit_version)` also opens a
disposable accessor for independently inspecting the pinned rows.

## What the pin verifies

The dataset manifest records the PIT version, ordered cutoffs, training
scope, calendar policy, recipe name and version, parameters, fitted state,
and canonical output schema. The PIT manifest records the series, requested
bounds, row count, and acquisition IDs present in the retained lineage.
Capture reads one committed query result, including the original clocks,
lineage and all recorded rows within the scope. A retained bounded slice can
include empty results and gaps that already existed in the store. Legacy
rows can carry unknown acquisition provenance.

Files are addressed by the SHA-256 of their bytes. The resolver checks each
referenced file before using it. The archive stores bounded PIT rows as
Parquet and the reference output as Arrow IPC to preserve its exact types.
Rebuild comparison uses the ordered Arrow table with column names and
types, values, and null positions.
A missing or altered file, wrong recipe version, or output mismatch raises
`ReplayError`. The resolver uses only the local archive and creates no
provider adapters. The recipe owns its computation and must use the
supplied PIT accessor for data.

This bounded path retains accepted PIT rows and their receipt evidence. Raw
provider payloads, full-store commit history, and acquisition retries remain
separate concerns. Build a new pin when the intended inputs or recipe change.

Feature frames freshly persisted by `materialize` record a separate
`fit_state_id` in their metadata. The artifact identity includes the
realization, fit slice, and serialized state. A template's caller-provided
state ID remains available inside its original state object.
