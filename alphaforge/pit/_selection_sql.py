"""Read bounded PIT selections against DuckDB's timestamp storage."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Sequence

import duckdb
import pandas as pd

from ._selection import PITSelectionResult, ResolvedSelection
from .exceptions import PITContractError

_UTC = "datetime64[ns, UTC]"
_ROW_SCHEMA = {
    "request_id": "object", "series_key": "object", "cutoff": _UTC,
    "cutoff_boundary": "object", "source_obs_date": _UTC, "source_asof_utc": _UTC,
    "value": "float64", "release_time_utc": _UTC, "revision_id": "object",
    "source": "object", "meta_json": "object", "ingested_utc": _UTC,
}
_REQUEST_SCHEMA = {
    "request_id": "object", "series_key": "object", "cutoff": _UTC,
    "cutoff_boundary": "object", "start_obs": _UTC, "end_obs": _UTC,
    "candidate_observation": _UTC, "row_count": "int64", "outcome": "object", "coverage": "object",
}

# Rank the full eligible group before applying a policy. For newest-observation
# requests, resolve the raw latest observation before filtering unavailable ranks.
_SELECTION_SQL = """
WITH eligible AS (
    SELECT r.ordinal, r.mode, r.rank, r.horizon_us, r.newest_only, p.obs_date, p.asof_utc
    FROM pit_selection_requests r
    JOIN pit_observations p ON p.series_key = r.series_key
        AND p.obs_date BETWEEN r.lower_obs AND r.upper_obs
        AND p.asof_utc <= r.release_bound
        AND (NOT r.exclusive OR p.asof_utc < r.release_bound)
), candidates AS (
    SELECT ordinal, MAX(obs_date) AS candidate FROM eligible GROUP BY ordinal
), ranked AS (
    SELECT e.*, ROW_NUMBER() OVER (
        PARTITION BY e.ordinal, e.obs_date ORDER BY e.asof_utc
    ) AS release_rank
    FROM eligible e JOIN candidates c USING (ordinal)
    WHERE NOT e.newest_only OR e.obs_date = c.candidate
), selected AS (
    SELECT * FROM ranked
    WHERE mode = 'latest'
       OR (mode = 'first' AND release_rank = 1)
       OR (mode = 'rank' AND release_rank = rank)
       OR (mode = 'horizon' AND date_diff('microsecond', obs_date, asof_utc) <= horizon_us)
    QUALIFY ROW_NUMBER() OVER (PARTITION BY ordinal, obs_date ORDER BY asof_utc DESC) = 1
)
SELECT r.ordinal, c.candidate, s.obs_date AS source_obs_date, s.asof_utc AS source_asof_utc,
       p.value, p.release_time_utc, p.revision_id, p.source, p.meta_json, p.ingested_utc
FROM pit_selection_requests r
LEFT JOIN candidates c USING (ordinal)
LEFT JOIN selected s USING (ordinal)
LEFT JOIN pit_observations p ON p.series_key = r.series_key
    AND p.obs_date = s.obs_date AND p.asof_utc = s.asof_utc
ORDER BY r.ordinal, s.obs_date
"""


def duckdb_timestamp(value: pd.Timestamp, *, round_up: bool = False) -> datetime:
    """Bind a UTC-naive timestamp on DuckDB's microsecond grid."""
    floor = value.to_pydatetime(warn=False)
    return floor + timedelta(microseconds=1) if round_up and value.nanosecond else floor


def _request_parameters(items: Sequence[ResolvedSelection]) -> pd.DataFrame:
    records = []
    for ordinal, item in enumerate(items):
        mode, parameter = item.policy
        cutoff = item.request.cutoff
        exclusive = cutoff.boundary == "exclusive"
        horizon = pd.Timedelta(parameter) if mode == "horizon" else pd.Timedelta(0)
        if pd.isna(horizon):
            raise PITContractError("A PIT selection horizon must be a valid duration.")
        records.append({
            "ordinal": ordinal, "series_key": item.request.series.series_key,
            "lower_obs": duckdb_timestamp(item.bounds.start.tz_localize(None), round_up=True),
            "upper_obs": duckdb_timestamp(item.bounds.end.tz_localize(None)),
            "release_bound": duckdb_timestamp(cutoff.at.tz_localize(None), round_up=exclusive),
            "exclusive": exclusive, "mode": mode,
            "rank": min(parameter, 2**63 - 1) if isinstance(parameter, int) else 0,
            "horizon_us": int(horizon // pd.Timedelta(microseconds=1)),
            "newest_only": item.request.observations == "latest_observation",
        })
    # DuckDB binds physical TIMESTAMP (microseconds), including dates beyond
    # Pandas's nanosecond range.
    return pd.DataFrame.from_records(records, coerce_float=False).astype({
        name: "datetime64[us]" for name in ("lower_obs", "upper_obs", "release_bound")
    })


def _empty(schema: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in schema.items()})


def read_selection_batch(
    connection: duckdb.DuckDBPyConnection,
    items: Sequence[ResolvedSelection],
    *,
    pin: str | None = None,
) -> PITSelectionResult:
    if not items:
        return PITSelectionResult(_empty(_ROW_SCHEMA), _empty(_REQUEST_SCHEMA), pin)

    parameters = _request_parameters(items)
    # A separate reader excludes caller writes. One SELECT fixes a common
    # committed state across the entire batch.
    with connection.cursor() as reader:
        reader.register("pit_selection_requests", parameters)
        result = reader.execute(_SELECTION_SQL).fetchdf()

    candidates = result.drop_duplicates("ordinal")["candidate"].reset_index(drop=True)
    chosen = result.loc[result["source_obs_date"].notna()].reset_index(drop=True)
    counts = chosen.groupby("ordinal").size().reindex(range(len(items)), fill_value=0)
    requests = pd.DataFrame({
        "request_id": [item.request.request_id for item in items],
        "series_key": [item.request.series.series_key for item in items],
        "cutoff": [item.request.cutoff.at for item in items],
        "cutoff_boundary": [item.request.cutoff.boundary for item in items],
        "start_obs": [item.bounds.start for item in items],
        "end_obs": [item.bounds.end for item in items],
        "candidate_observation": pd.to_datetime(candidates.where(parameters["newest_only"]), utc=True),
        "row_count": counts,
        "outcome": "no_match",
        "coverage": "pinned_scope" if pin is not None else "unknown",
    })
    exact = requests["start_obs"] == requests["end_obs"]
    rank_missing = (parameters["mode"] == "rank") & (exact | parameters["newest_only"]) & candidates.notna()
    requests.loc[rank_missing, "outcome"] = "rank_unavailable"
    requests.loc[counts > 0, "outcome"] = "matched"

    coordinates = requests.loc[chosen["ordinal"], ["request_id", "series_key", "cutoff", "cutoff_boundary"]]
    rows = pd.concat([coordinates.reset_index(drop=True), chosen.drop(columns=["ordinal", "candidate"])], axis=1)
    for name in ("source_obs_date", "source_asof_utc", "release_time_utc", "ingested_utc"):
        rows[name] = pd.to_datetime(rows[name], utc=True)
    if rows.empty:
        rows = _empty(_ROW_SCHEMA)
    return PITSelectionResult(rows, requests, pin)
