"""Construct bounded point-in-time requests without reading a store."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

import pandas as pd

from alphaforge.time.ref_period import RefPeriod

from ._selection import (
    PITCutoff,
    PITObservationBounds,
    PITSelectionRequest,
    _utc_coordinate,
    _validate_cutoff_boundary,
    resolve_selection_bounds,
)
from .exceptions import PITContractError
from .models import SnapshotSeriesSpec

_NANOSECONDS_PER_UNIT = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}
_MAX_TIMESTAMP_TICKS = 2**63 - 1


def snapshot_requests(
    series: SnapshotSeriesSpec,
    cutoffs: Sequence[PITCutoff],
    *,
    observation_bounds: PITObservationBounds | None = None,
) -> tuple[PITSelectionRequest, ...]:
    """Schedule one bounded snapshot for each cutoff, in supplied order."""
    resolve_selection_bounds(series, observation_bounds)
    return _scheduled_requests("snapshot", series, cutoffs, observation_bounds)


def observation_history_requests(
    series: SnapshotSeriesSpec,
    observation: RefPeriod | pd.Timestamp,
    cutoffs: Sequence[PITCutoff],
) -> tuple[PITSelectionRequest, ...]:
    """Select what each cutoff could see for the same exact observation."""
    _require_unbounded_series(series)
    target, bounds = _exact_observation(series, observation)
    return _scheduled_requests("observation", target, cutoffs, bounds)


def maturity_requests(
    series: SnapshotSeriesSpec,
    anchors: Sequence[tuple[RefPeriod | pd.Timestamp, pd.Timestamp]],
    offsets: Sequence[pd.Timedelta],
    *,
    boundary: Literal["inclusive", "exclusive"] = "inclusive",
) -> tuple[PITSelectionRequest, ...]:
    """Add elapsed offsets in UTC to the supplied anchor for each observation."""
    _require_unbounded_series(series)
    _validate_cutoff_boundary(boundary)
    ordered_offsets = tuple(offsets)
    if any(not isinstance(offset, pd.Timedelta) for offset in ordered_offsets):
        raise PITContractError("A maturity offset must be a valid pandas Timedelta duration.")
    requests: list[PITSelectionRequest] = []
    for observation, anchor in anchors:
        target, bounds = _exact_observation(series, observation)
        anchor_utc = _utc_coordinate(anchor, "Maturity anchor")
        for offset in ordered_offsets:
            at = _add_elapsed(anchor_utc, offset)
            requests.append(PITSelectionRequest(
                request_id=f"maturity:{len(requests)}",
                series=target,
                cutoff=PITCutoff(at, boundary),
                observation_bounds=bounds,
            ))
    return tuple(requests)


def _add_elapsed(anchor: pd.Timestamp, offset: pd.Timedelta) -> pd.Timestamp:
    # Compute the exact sum before choosing a pandas storage unit. Either
    # operand can have finer precision than their result needs.
    ticks = int(anchor.asm8.astype("int64")) * _NANOSECONDS_PER_UNIT[anchor.unit]
    ticks += int(offset.asm8.astype("int64")) * _NANOSECONDS_PER_UNIT[offset.unit]
    if abs(ticks) <= _MAX_TIMESTAMP_TICKS:
        return pd.Timestamp(ticks, unit="ns", tz="UTC")
    microseconds, remainder = divmod(ticks, 1000)
    if remainder or abs(microseconds) > _MAX_TIMESTAMP_TICKS:
        raise PITContractError("Maturity cutoff is outside the supported timestamp range or precision.")
    return pd.Timestamp(microseconds, unit="us", tz="UTC")


def _scheduled_requests(
    kind: str,
    series: SnapshotSeriesSpec,
    cutoffs: Sequence[PITCutoff],
    bounds: PITObservationBounds | None,
) -> tuple[PITSelectionRequest, ...]:
    requests = []
    for index, cutoff in enumerate(cutoffs):
        if not isinstance(cutoff, PITCutoff):
            raise PITContractError("Slice schedules require PITCutoff values.")
        requests.append(PITSelectionRequest(
            request_id=f"{kind}:{index}", series=series, cutoff=cutoff, observation_bounds=bounds,
        ))
    return tuple(requests)


def _require_unbounded_series(series: SnapshotSeriesSpec) -> None:
    if series.start_ref is not None or series.end_ref is not None:
        raise PITContractError("An exact observation schedule requires an unbounded series template.")


def _exact_observation(
    series: SnapshotSeriesSpec, observation: RefPeriod | pd.Timestamp,
) -> tuple[SnapshotSeriesSpec, PITObservationBounds | None]:
    if isinstance(observation, RefPeriod):
        series = replace(series, start_ref=observation, end_ref=observation)
        resolve_selection_bounds(series, None)
        return series, None
    if not isinstance(observation, pd.Timestamp):
        raise PITContractError("An exact observation must be a RefPeriod or a timezone-aware pandas Timestamp.")
    return series, PITObservationBounds(observation, observation)
