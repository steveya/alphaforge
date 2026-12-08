"""Rehearse opening a 0.1.0 PIT store and adopting its retained state."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from alphaforge import PITAccessor
from alphaforge.data.cache_layer import CacheLayer, record_adapter_acquisition
from alphaforge.data.query import Query
from alphaforge.data.sources.fred import FREDSourceAdapter
from alphaforge.features.realization import FitState
from alphaforge.store.duckdb_parquet import DuckDBParquetStore

SERIES = "legacy-gdp"
OBSERVATION = pd.Timestamp("2024-12-31T00:00:00Z")
RELEASES = (pd.Timestamp("2025-01-10T14:00:00Z"), pd.Timestamp("2025-01-24T14:00:00Z"))
QUERY = Query("macro.fred", ["value"], start=OBSERVATION, end=OBSERVATION, asof=RELEASES[0],
              entities=[SERIES])
STATE_ID = "legacy-calibration"
STATE = b"synthetic-calibration-created-by-0.1.0"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def check_history(pit: PITAccessor) -> None:
    require(pit.get_snapshot(SERIES, RELEASES[0] - pd.Timedelta(microseconds=1)).empty,
            "An upgraded PIT release appeared before its original cutoff")
    for cutoff, expected in zip(RELEASES, (100.0, 110.0), strict=True):
        snapshot = pit.get_snapshot_multi([SERIES], cutoff)
        require(snapshot["value"].tolist() == [expected], "Old PIT value changed on upgrade")
        require(snapshot["obs_date"].tolist() == [OBSERVATION]
                and snapshot["source_asof_utc"].tolist() == [cutoff], "Old PIT lineage changed on upgrade")


def seed(root: Path) -> None:
    require(version("steveya-alphaforge") == "0.1.0", "Seed the store with the released 0.1.0 wheel")
    root.mkdir(parents=True, exist_ok=False)
    store = DuckDBParquetStore(root=str(root))
    with store.conn() as conn:
        pit = PITAccessor(conn)
        rows = pd.DataFrame({
            "series_key": [SERIES, SERIES], "obs_date": [OBSERVATION, OBSERVATION],
            "asof_utc": RELEASES, "value": [100.0, 110.0], "source": ["fixture", "fixture"],
        })
        pit.upsert_pit_observations(rows, strict="error")
        check_history(pit)
        cache = CacheLayer(conn, namespace="upgrade-fixture")
        receipt = record_adapter_acquisition(
            rows.iloc[:1], query=QUERY, source="fred", namespace=cache.namespace,
            contract=FREDSourceAdapter("fixture-key").describe(QUERY.table),
            parser_version="upgrade-fixture:1", acquired_at=RELEASES[0], cache=cache, series_key=SERIES,
        )
        store.put_state(FitState(STATE_ID, {"window": 2}), STATE)
        (root / "baseline.json").write_text(
            json.dumps({"duckdb": version("duckdb"), "acquisition": json.loads(receipt.to_json())}),
            encoding="utf-8",
        )


def verify(root: Path) -> None:
    from alphaforge.store.replay import DatasetReplayStore, PITReplayBounds

    require(version("steveya-alphaforge") != "0.1.0", "Verify using the candidate wheel")
    require((root / "alphaforge.duckdb").is_file(), "Missing seeded DuckDB store")
    baseline = json.loads((root / "baseline.json").read_text(encoding="utf-8"))
    require(baseline["duckdb"] == version("duckdb"), "Use the same DuckDB version in both environments")
    store = DuckDBParquetStore(root=str(root))
    with store.conn() as conn, TemporaryDirectory(prefix="alphaforge-upgrade-") as scratch:
        pit = PITAccessor(conn)
        check_history(pit)
        cache = CacheLayer(conn, namespace="upgrade-fixture")
        receipt = cache.get_acquisition_manifest(baseline["acquisition"]["acquisition_id"])
        require(receipt is not None and json.loads(receipt.to_json()) == baseline["acquisition"],
                "Old cache acquisition receipt changed on upgrade")
        cached = cache.lookup_fetch_with_manifest(query=QUERY, source="fred", is_pit=True, series_key=SERIES)
        require(cached is not None and cached[0]["value"].tolist() == [100.0] and cached[2] == receipt,
                "Old cache payload failed validation on upgrade")
        require(store.get_state(STATE_ID) == STATE, "Old fitted-state bytes changed on upgrade")
        archive = DatasetReplayStore(scratch)
        pin = archive.capture_pit(pit, PITReplayBounds((SERIES,), OBSERVATION, OBSERVATION, RELEASES[-1]))
        with archive.open_pit(pin) as restored:
            check_history(restored)
        require(archive.read_manifest(pin)["acquisition_ids"] == [],
                "Legacy PIT rows acquired an unsupported provenance claim")
    print("Verified 0.1.0 PIT releases, cache receipt, fit state, and first bounded pin.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["seed", "verify"])
    parser.add_argument("store", type=Path)
    args = parser.parse_args()
    if args.action == "seed":
        seed(args.store)
    else:
        verify(args.store)


if __name__ == "__main__":
    main()
