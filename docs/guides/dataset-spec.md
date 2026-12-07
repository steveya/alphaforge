# Dataset Spec Guide

`DatasetSpec` is the declarative contract for reproducible dataset builds.

For new research assembly code, treat it as the canonical dataset-building
surface.

## Main components

- `UniverseSpec`: entity universe
- `TimeSpec`: start/end/calendar/grid/asof settings
- `FeatureRequest`: feature template + params (+ optional slice override)
- `FeatureRequestGroup`: composable group of feature requests with inherited
  tags, key prefixes, and slice overrides
- `TargetRequest`: target template + params/horizon/name
- `JoinPolicy`: feature join policy (`inner` or `outer`)
- `MissingnessPolicy`: final row policy (`drop_if_any_nan` or `keep`)

## Typical build flow

1. Create `DataContext` with sources, calendar, and store.
2. Define features and target requests.
3. Assemble `DatasetSpec`.
4. Call `build_dataset(ctx, spec, persist=True)`.
5. Consume `DatasetArtifact` (`X`, `y`, `catalog`, metadata).

## Template composition

`DatasetSpec.features` can contain either flat `FeatureRequest` objects or
nested `FeatureRequestGroup` objects.

Composition rules are explicit:

- group `tags` are inherited by all nested requests
- more specific tags win on key collision:
  outer group -> inner group -> request
- group `slice_override` is inherited per field
- request-level `slice_override` wins per field when both are present
- group `key` prefixes nested request keys with `/`

Example:

```python
from alphaforge.features.dataset_spec import FeatureRequest, FeatureRequestGroup, SliceOverride

features = [
    FeatureRequestGroup(
        key="macro",
        tags={"family": "macro", "recipe": "volatility"},
        slice_override=SliceOverride(lookback=pd.Timedelta(days=30)),
        requests=[
            FeatureRequest(
                template=CarryTemplate(),
                key="carry",
                tags={"series": "carry"},
            ),
            FeatureRequest(
                template=InflationTemplate(),
                key="inflation",
                tags={"series": "cpi"},
            ),
        ],
    )
]
```

The resulting feature catalog records request-level composition metadata such
as:

- `request_key`
- `template_name`
- `template_version`
- merged `tags_json`

## Slice overrides

Use `SliceOverride` on a per-feature/per-target basis when a request needs a different lookback, grid, or as-of value than the global spec.

When a request lives inside a `FeatureRequestGroup`, the group override is
applied first and the request override refines it.

## Join policy

`JoinPolicy` controls how feature families combine before final missingness
handling.

- `inner`: keep only timestamps/entities present across all feature families
- `outer`: union feature-family rows first, then rely on the missingness policy
  to decide what survives

The builder always aligns features onto the explicit evaluation grid defined by
`TimeSpec`, so join policy governs feature-family composition, not whether the
dataset has a deterministic time/entity index.

Composition happens before expansion onto that grid. With `inner`, a row absent
from any family has missing values for every feature after grid expansion; with
`outer`, values from the available families remain at that row.

## Missingness policy

- `drop_if_any_nan`: keep only final rows where every feature column and the
  target are present
- `keep`: preserve the aligned dataset even when some features or target rows
  are missing

An empty feature frame must retain its declared columns. The builder preserves
those columns as missing values, so unavailable features cannot silently vanish
from the dataset or evade `drop_if_any_nan`.

## Template behavior expectations

Feature templates are expected to return a `FeatureFrame` whose:

- `X` uses a `MultiIndex` of `(ts_utc, entity_id)`
- `catalog` contains one row per feature id
- output timestamps respect the requested slice semantics, especially `asof`
  for PIT-sensitive templates

The dataset builder preserves request tags, annotates request/template metadata
in the catalog, and keeps leakage detection as a best-effort warning when a
template returns timestamps beyond the requested `asof`.

On daily grids (`B`, `sessions`, `daily`), UTC midnight timestamps are
interpreted as session labels and mapped to session closes. When a label and
an explicit close map to the same cell, the explicit close takes priority.
This applies to features and targets, including older two-level targets with
timestamp and entity levels in that order. A timestamp-only target is
broadcast across the requested entities after alignment. Use an explicit
event grid for a close that itself falls at UTC midnight.

## Fitted feature materialization

When calling `materialize(..., fit_slice=...)`, the effective training slice is
part of the realization cache identity. Changing its time range, entities,
as-of cutoff or grid causes a separate materialization. The effective training
slice is also recorded in the frame metadata and lineage. Calls without an
explicit training slice fit on the output slice and use the same cache identity
as passing that slice explicitly. Old materializations whose IDs omitted training
context are recomputed rather than reused. Callers doing train/test evaluation
should supply their training slice explicitly.

## Built-in notebook-ready templates

Alphaforge now ships a small built-in template family for common market-price
research work:

- `LagReturnsTemplate`
- `RollingVolatilityTemplate`

These templates use the canonical adapter-backed loading path
(`DataContext.from_adapters(...)` plus `ctx.load(...)`) and are intended to
replace repeated notebook helper cells for lagged returns and trailing
volatility windows.

For declared adapters these templates load native observations. The dataset
builder applies the evaluation grid. An `asof` request still requires an
adapter that supports point-in-time availability.

```python
from alphaforge.features import LagReturnsTemplate, RollingVolatilityTemplate

FeatureRequestGroup(
    key="volatility",
    tags={"recipe": "volatility"},
    requests=[
        FeatureRequest(
            template=LagReturnsTemplate(),
            key="returns",
            params={"dataset": "market.ohlcv", "source": "market", "lags": [1, 5, 10]},
        ),
        FeatureRequest(
            template=RollingVolatilityTemplate(),
            key="trailing_vol",
            params={
                "dataset": "market.ohlcv",
                "source": "market",
                "windows": [5, 10, 21],
                "lag": 1,
                "annualization_factor": 252,
            },
        ),
    ],
)
```

## Output contract

`build_dataset` returns a `DatasetArtifact` with:

- `X`: `pd.DataFrame` indexed by `(ts_utc, entity_id)`
- `y`: `pd.Series` aligned to `X`
- `catalog`: feature catalog dataframe
- `meta` / `aux`: metadata payloads

See the [API reference](../api/dataset-spec.md) for full typed fields.
