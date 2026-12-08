"""Compare one committed PIT batch with existing serial decision reads."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import pandas as pd

from alphaforge import (
    PITAccessor,
    PITCutoff,
    PITObservationBounds,
    PITSelectionRequest,
    SnapshotSeriesSpec,
)

_FIELDS = ["request_id", "series_key", "source_obs_date", "source_asof_utc", "value"]


@dataclass(frozen=True)
class Decision:
    cutoff: pd.Timestamp
    bounds: PITObservationBounds


@dataclass(frozen=True)
class Workload:
    keys: tuple[str, ...]
    decisions: tuple[Decision, ...]
    newest_only: bool

    def requests(self) -> list[PITSelectionRequest]:
        return [
            PITSelectionRequest(
                request_id=f"{i}:{key}", series=SnapshotSeriesSpec(key),
                cutoff=PITCutoff(decision.cutoff), observation_bounds=decision.bounds,
                observations="latest_observation" if self.newest_only else "all",
            )
            for i, decision in enumerate(self.decisions)
            for key in self.keys
        ]


def _fixture(name: str) -> tuple[pd.DataFrame, Workload]:
    if name == "currency":
        keys = tuple(f"fx-{n:02}" for n in range(10))
        dates = pd.date_range("2020-01-01", periods=410, freq="D", tz="UTC")
        decisions = tuple(
            Decision(day + pd.Timedelta(hours=16), PITObservationBounds(day - pd.Timedelta(days=6), day))
            for day in dates[15::4]
        )
        release_days = (0, 3)
    else:
        keys = tuple(f"macro-{n:02}" for n in range(24))
        dates = pd.date_range("2010-01-31", periods=105, freq="ME", tz="UTC")
        decisions = tuple(
            Decision(dates[i] + pd.Timedelta(days=12), PITObservationBounds(dates[i - 23], dates[i]))
            for i in range(25, len(dates))
        )
        release_days = (5, 17, 41)

    rows = pd.DataFrame([
        (key, obs, obs + pd.Timedelta(days=lag, hours=8), float(i * 10 + revision + k))
        for k, key in enumerate(keys)
        for i, obs in enumerate(dates)
        for revision, lag in enumerate(release_days)
    ], columns=["series_key", "obs_date", "asof_utc", "value"])
    return rows, Workload(keys, decisions, name == "currency")


def _read_serial(pit: PITAccessor, workload: Workload) -> pd.DataFrame:
    frames = []
    for i, decision in enumerate(workload.decisions):
        if workload.newest_only:
            rows = pit.get_snapshot_multi(
                workload.keys, decision.cutoff, start=decision.bounds.start, end=decision.bounds.end,
            ).rename(columns={"obs_date": "source_obs_date"})
            rows = rows.drop_duplicates("series_key", keep="last")
        else:
            rows = pit.build_snapshot_panel_long([
                SnapshotSeriesSpec(
                    key, start_ref=decision.bounds.start, end_ref=decision.bounds.end, freq="M",
                ) for key in workload.keys
            ], decision.cutoff)
        frames.append(rows.assign(request_id=f"{i}:" + rows["series_key"])[_FIELDS])
    return pd.concat(frames, ignore_index=True)


def run(workload_name: str, mode: str, repeats: int) -> dict[str, object]:
    rows, workload = _fixture(workload_name)
    with TemporaryDirectory(prefix="alphaforge-slice-benchmark-") as tmp:
        path = Path(tmp) / "pit.duckdb"
        with duckdb.connect(str(path)) as connection:
            PITAccessor(connection).upsert_pit_observations(rows)

        timings = []
        with duckdb.connect(str(path)) as connection:
            pit = PITAccessor(connection)
            for _ in range(repeats + 1):
                start = perf_counter()
                selected = (
                    pit.select_slices(workload.requests()).rows[_FIELDS]
                    if mode == "batch" else _read_serial(pit, workload)
                )
                timings.append(perf_counter() - start)

        selected = selected.sort_values(["request_id", "source_obs_date"]).reset_index(drop=True)
        payload = selected.to_json(orient="records", date_format="iso", date_unit="us").encode()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {
            "workload": workload_name, "mode": mode, "rows": len(selected),
            "requests": len(workload.keys) * len(workload.decisions),
            "digest": hashlib.sha256(payload).hexdigest(), "stored_rows": len(rows),
            "cold_seconds": timings[0], "median_warm_seconds": median(timings[1:]),
            "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
            "store_bytes": path.stat().st_size,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=("currency", "nowcast"))
    parser.add_argument("mode", choices=("serial", "batch"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one warm repetition is required")
    print(json.dumps(run(args.workload, args.mode, args.repeats)))
