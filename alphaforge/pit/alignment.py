"""Backward alignment of point-in-time snapshots."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from ._selection import PITCutoff
from .exceptions import PITContractError

_ALIGNMENT_COLUMNS = {
    "source_obs_date", "source_value", "snapshot_asof_utc", "age", "is_stale", "alignment_status",
}


def _utc_index(index: pd.Index) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(index, utc=True, format="mixed"), name=index.name)


def _predecessors(rows: pd.DataFrame, targets: pd.DatetimeIndex) -> pd.DataFrame:
    aligned = rows.loc[rows.index.notna()].sort_index().reindex(targets, method="ffill")
    if targets.hasnans:
        aligned.loc[targets.isna()] = pd.NA
    return aligned


def align_pit_snapshot(
    snapshot: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    *,
    snapshot_asof: pd.Timestamp,
    max_staleness: pd.Timedelta,
    freshness_clock: Literal["observation", "release"] = "observation",
) -> pd.DataFrame:
    """Carry one already selected PIT observation series onto a target grid.

    Input rows use ``obs_date``, ``source_asof_utc``, and ``value`` as in
    ``get_snapshot_multi``. Select a separate snapshot at each decision cutoff
    when reconstructing historical decisions. A single snapshot always keeps
    its original cutoff, including when aligned to earlier dates.
    """
    cutoff = PITCutoff(snapshot_asof).at
    if freshness_clock not in {"observation", "release"}:
        raise PITContractError("freshness_clock must be 'observation' or 'release'.")
    limit = pd.Timedelta(max_staleness)
    if pd.isna(limit) or limit < pd.Timedelta(0):
        raise PITContractError("max_staleness must be finite and nonnegative.")

    required = {"obs_date", "source_asof_utc", "value"}
    if not snapshot.columns.is_unique or not required.issubset(snapshot.columns):
        raise PITContractError("Snapshot requires unique obs_date, source_asof_utc, and value columns.")
    if _ALIGNMENT_COLUMNS.intersection(snapshot.columns):
        raise PITContractError("Snapshot contains reserved alignment columns.")
    if "series_key" in snapshot and (
        snapshot["series_key"].isna().any() or snapshot["series_key"].nunique() > 1
    ):
        raise PITContractError("Align one series at a time with known series keys.")

    rows = snapshot.rename(columns={"obs_date": "source_obs_date"})
    observations = _utc_index(pd.Index(rows["source_obs_date"]))
    releases = _utc_index(pd.Index(rows["source_asof_utc"]))
    targets = _utc_index(target_index)
    if observations.hasnans or not observations.is_unique or targets.hasnans:
        raise PITContractError("Alignment requires unique observations and valid observation and target dates.")
    if releases.hasnans or (releases > cutoff).any():
        raise PITContractError("Source releases must be known and at or before the snapshot cutoff.")

    rows["source_obs_date"] = observations
    rows["source_asof_utc"] = releases
    rows.index = observations
    aligned = _predecessors(rows, targets)
    clock = "source_obs_date" if freshness_clock == "observation" else "source_asof_utc"
    age = targets - pd.DatetimeIndex(aligned[clock])
    stale = age > limit
    aligned["source_value"] = aligned["value"]
    aligned["value"] = aligned["value"].mask(stale)
    aligned["snapshot_asof_utc"] = cutoff
    aligned["age"] = age
    aligned["is_stale"] = stale
    status = pd.Series("matched", index=targets, dtype="string")
    status.loc[stale] = "stale"
    status.loc[aligned["source_value"].isna()] = "missing"
    status.loc[aligned["source_obs_date"].isna()] = "no_prior"
    aligned["alignment_status"] = status
    return aligned


def forward_fill_with_staleness(
    snapshot: pd.Series,
    *,
    max_staleness: pd.Timedelta,
    target_index: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Carry the latest non-null value and its own observation date."""
    rows = snapshot.dropna().to_frame("value")
    rows.index = _utc_index(rows.index)
    rows["source_obs_date"] = rows.index
    targets = _utc_index(snapshot.index.sort_values() if target_index is None else target_index)
    aligned = _predecessors(rows, targets)
    age = targets - pd.DatetimeIndex(aligned["source_obs_date"])
    stale = age > max_staleness
    return aligned.assign(
        value=aligned["value"].mask(stale), age=age, is_stale=stale,
        age_days=age / pd.Timedelta(days=1),
    )
