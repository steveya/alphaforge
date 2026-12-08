"""Shared selection semantics for releases visible in one store state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from .exceptions import PITContractError
from .models import SnapshotSeriesSpec

ObservationSelection = Literal["all", "latest_observation"]
NormalizedReleasePolicy = tuple[str, int | pd.Timedelta | None]


@dataclass(frozen=True)
class PITCutoff:
    at: pd.Timestamp
    boundary: Literal["inclusive", "exclusive"] = "inclusive"

    def __post_init__(self) -> None:
        if self.boundary not in {"inclusive", "exclusive"}:
            raise PITContractError("PIT cutoff boundary must be 'inclusive' or 'exclusive'.")
        at = pd.Timestamp(self.at)
        if pd.isna(at) or at.tzinfo is None:
            raise PITContractError("PIT cutoff must be a valid timezone-aware timestamp.")
        object.__setattr__(self, "at", at.tz_convert("UTC"))


@dataclass(frozen=True)
class PITObservationBounds:
    """Inclusive endpoints on the stored observation axis."""

    start: pd.Timestamp
    end: pd.Timestamp

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = pd.Timestamp(getattr(self, name))
            if pd.isna(value) or value.tzinfo is None:
                raise PITContractError("Observation bounds require timezone-aware timestamps.")
            object.__setattr__(self, name, value.tz_convert("UTC"))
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
class PITSelectionResult:
    """Long selected rows, one summary per request, and optional verified pin."""

    rows: pd.DataFrame
    requests: pd.DataFrame
    pit_pin: str | None = None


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
