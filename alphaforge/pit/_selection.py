"""Shared selection semantics for releases visible in one store state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from alphaforge.time.ref_period import (
    coerce_ref_period,
    normalize_obs_date_anchor,
    normalize_ref_freq,
)

from .exceptions import PITContractError
from .models import SnapshotSeriesSpec

ObservationSelection = Literal["all", "latest_observation"]
NormalizedReleasePolicy = tuple[str, int | pd.Timedelta | None]


def _utc_coordinate(value: pd.Timestamp, name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise PITContractError(f"{name} requires a valid timezone-aware timestamp.")
    timestamp = timestamp.tz_convert("UTC")
    if not 1 <= timestamp.year <= 9999:
        raise PITContractError(f"{name} must be in UTC years 1 through 9999.")
    return timestamp


def _validate_cutoff_boundary(boundary: str) -> None:
    if boundary not in {"inclusive", "exclusive"}:
        raise PITContractError("PIT cutoff boundary must be 'inclusive' or 'exclusive'.")


@dataclass(frozen=True)
class PITCutoff:
    at: pd.Timestamp
    boundary: Literal["inclusive", "exclusive"] = "inclusive"

    def __post_init__(self) -> None:
        _validate_cutoff_boundary(self.boundary)
        object.__setattr__(self, "at", _utc_coordinate(self.at, "PIT cutoff"))


@dataclass(frozen=True)
class PITObservationBounds:
    """Inclusive endpoints on the stored observation axis."""

    start: pd.Timestamp
    end: pd.Timestamp

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            object.__setattr__(self, name, _utc_coordinate(getattr(self, name), "Observation bound"))
        if self.start > self.end:
            raise PITContractError("Observation bounds are reversed.")


@dataclass(frozen=True, kw_only=True)
class PITSelectionRequest:
    """One bounded series and cutoff, identified by the caller."""

    request_id: str
    series: SnapshotSeriesSpec
    cutoff: PITCutoff
    observation_bounds: PITObservationBounds | None = None
    observations: ObservationSelection = "all"


@dataclass(frozen=True)
class RecordedStoreVersion:
    """Identify one accepted commit and its position within a store lineage."""

    lineage_id: str
    version_id: str
    sequence: int


@dataclass(frozen=True)
class PITSelectionResult:
    """Long selected rows, one summary per request, and optional verified pin."""

    rows: pd.DataFrame
    requests: pd.DataFrame
    pit_pin: str | None = None
    recorded_version: RecordedStoreVersion | None = None


def snapshot_bounds_from_spec(spec: SnapshotSeriesSpec) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    anchor = normalize_obs_date_anchor(spec.obs_date_anchor)
    freq = normalize_ref_freq(spec.freq)

    def resolve(ref_value: object | None) -> pd.Timestamp | None:
        if ref_value is None:
            return None
        try:
            period = coerce_ref_period(ref_value, freq=freq, obs_date_anchor=anchor)
        except ValueError as exc:
            raise PITContractError(str(exc)) from exc
        return period.obs_date(anchor=anchor)

    return resolve(spec.start_ref), resolve(spec.end_ref)


def resolve_selection_bounds(
    series: SnapshotSeriesSpec, bounds: PITObservationBounds | None,
) -> PITObservationBounds:
    if bounds is not None:
        if series.start_ref is not None or series.end_ref is not None:
            raise PITContractError("Specify either instant bounds or reference bounds.")
        if not isinstance(bounds, PITObservationBounds):
            raise PITContractError("Instant bounds must be a PITObservationBounds value.")
        return bounds
    if series.start_ref is None or series.end_ref is None:
        raise PITContractError("PIT selection requires both observation bounds.")
    start, end = snapshot_bounds_from_spec(series)
    assert start is not None and end is not None
    return PITObservationBounds(start, end)


@dataclass(frozen=True)
class ResolvedSelection:
    request: PITSelectionRequest
    bounds: PITObservationBounds
    policy: NormalizedReleasePolicy


@dataclass(frozen=True)
class ReleaseSelection:
    rows: pd.DataFrame
    outcome: Literal["matched", "no_match", "rank_unavailable"]
    candidate_observation: pd.Timestamp | None = None


def select_release_rows(
    eligible: pd.DataFrame,
    policy: NormalizedReleasePolicy,
    *,
    observations: ObservationSelection = "all",
    exact_observation: bool = False,
) -> ReleaseSelection:
    """Select events for one series, request, and store state.

    Eligible events have passed observation and availability bounds and are
    unique by observation and effective release timestamp.
    """
    if eligible.empty:
        return ReleaseSelection(eligible, "no_match")

    ordered = eligible.sort_values(["obs_date", "asof_utc"])
    candidate = None
    if observations == "latest_observation":
        candidate = pd.Timestamp(ordered["obs_date"].iloc[-1])
        ordered = ordered.loc[ordered["obs_date"] == candidate]

    mode, parameter = policy
    if mode == "rank":
        assert isinstance(parameter, int)
        rank = ordered.groupby("obs_date", sort=False).cumcount() + 1
        selected = ordered.loc[rank == parameter]
        if selected.empty and (exact_observation or candidate is not None):
            return ReleaseSelection(selected.reset_index(drop=True), "rank_unavailable", candidate)
    elif mode == "first":
        selected = ordered.drop_duplicates("obs_date", keep="first")
    elif mode in {"latest", "horizon"}:
        if mode == "horizon":
            maturity = ordered["obs_date"] + pd.Timedelta(parameter)
            ordered = ordered.loc[ordered["asof_utc"] <= maturity]
        selected = ordered.drop_duplicates("obs_date", keep="last")
    else:
        raise PITContractError(f"Unsupported release policy mode: {mode}")

    return ReleaseSelection(
        selected.reset_index(drop=True), "no_match" if selected.empty else "matched", candidate,
    )
