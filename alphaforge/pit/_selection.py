"""Shared selection semantics for releases visible in one store state."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

import pandas as pd

from .exceptions import PITContractError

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

    def duckdb_bound(self) -> tuple[Literal["<=", "<"], datetime]:
        """Compare microsecond storage against a cutoff at its original precision."""
        floor = self.at.tz_localize(None).to_pydatetime(warn=False)
        if self.boundary == "inclusive":
            return "<=", floor
        # When the cutoff is off-grid, the immediately preceding stored instant
        # is eligible even for a strict comparison.
        ceil = floor + timedelta(microseconds=1) if self.at.nanosecond else floor
        return "<", ceil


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
    """Select whole events that have already passed observation and availability bounds."""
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
