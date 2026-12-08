"""Rehearse the 1.0 pinned nowcast benchmark using installed distributions."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from contextlib import ExitStack
from datetime import date
from importlib.metadata import distribution, version
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock, patch

import duckdb
import pandas as pd
from nowcast_data.benchmark import pit_builder

from alphaforge import PITAccessor
from alphaforge.data.context import DataContext
from alphaforge.data.sources import alfred
from alphaforge.features.realization import FitState
from alphaforge.pit.adapters.fred import FREDALFREDAdapter
from alphaforge.store.replay import (
    DatasetReplayStore,
    PITReplayBounds,
    ReplayError,
    ReplaySpec,
)

NOWCAST_COMMIT = "17e48d3820f66891ec2afa9547d5e415ec92d554"
SERIES = (
    pit_builder.SeriesSpec(series_id="UNRATE", series_key="unrate", frequency="m", transform="diff"),
    pit_builder.SeriesSpec(series_id="GDPC1", series_key="gdpc1", frequency="q", transform="pctchange"),
)
CUTOFFS = (pd.Timestamp("2024-12-06T00:00:00Z"), pd.Timestamp("2025-01-11T00:00:00Z"))
START, END = date(2024, 4, 1), date(2024, 11, 1)
RAW_THROUGH = date(2025, 1, 10)
EXPORTS = ("data_raw.parquet", "data_tf.parquet", "vintages.parquet")
OBSERVATIONS = (
    ("gdpc1", pd.Timestamp("2024-04-01", tz="UTC")),
    ("gdpc1", pd.Timestamp("2024-07-01", tz="UTC")),
    ("unrate", pd.Timestamp("2024-10-01", tz="UTC")),
    ("unrate", pd.Timestamp("2024-11-01", tz="UTC")),
)
BOUNDS = PITReplayBounds(
    ("unrate", "gdpc1"), pd.Timestamp(START, tz="UTC"),
    pd.Timestamp(END, tz="UTC"), CUTOFFS[-1],
)
SPEC = ReplaySpec(
    CUTOFFS,
    PITReplayBounds(
        ("unrate",), pd.Timestamp("2024-10-01", tz="UTC"),
        pd.Timestamp(END, tz="UTC"), CUTOFFS[0],
    ),
    "UTC month-end and quarter-end labels from nowcast-data",
    {"consumer_commit": NOWCAST_COMMIT, "transforms": {"unrate": "diff", "gdpc1": "pct_change"}},
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def installed_metadata(module: ModuleType, name: str) -> dict:
    dist = distribution(name)
    installed = {Path(dist.locate_file(item)).resolve() for item in dist.files or ()}
    path = module.__file__
    require(path is not None and Path(path).resolve() in installed, f"{name} module is not wheel-owned")
    return json.loads(dist.read_text("direct_url.json") or "{}")


def ingest(pit: PITAccessor, *, corrected: bool) -> None:
    values = {
        "UNRATE": [
            ("2024-10-01", "2024-12-05", "2025-01-10", "4"),
            ("2024-11-01", "2024-12-05", "2025-01-09", "5.5" if corrected else "5"),
            ("2024-11-01", "2025-01-10", "2025-01-10", "6"),
        ],
        "GDPC1": [
            ("2024-04-01", "2024-12-05", "2025-01-10", "100"),
            ("2024-07-01", "2024-12-05", "2025-01-09", "125"),
            ("2024-07-01", "2025-01-10", "2025-01-10", "150"),
        ],
    }
    requests = []

    def provider_response(_client, url, params):
        require(url.endswith("/series/observations"), "Expected a revision-period request")
        require(
            (params["observation_start"], params["observation_end"], params["realtime_start"],
             params["realtime_end"], params["output_type"])
            == (str(START), str(END), "1776-07-04", str(RAW_THROUGH), "1"),
            "Provider request bounds or output type changed",
        )
        offset = int(params.get("offset", 0))
        requests.append((params["series_id"], offset))
        observations = [
            dict(date=obs, realtime_start=start, realtime_end=end, value=value)
            for obs, start, end, value in values[params["series_id"]][offset:offset + 2]
        ]
        return Mock(json=lambda: {"observations": observations, "count": 3, "offset": offset})

    ctx = DataContext.from_adapters(alfred.ALFREDRevisionAdapter("synthetic-fixture"))
    ctx.pit = pit
    with patch.object(FREDALFREDAdapter, "_request_with_retry", provider_response):
        for series in SERIES:
            count = pit_builder.ingest_alfred_revisions(ctx, series, start=START, end=END, through=RAW_THROUGH)
            require(count == 3, "Expected three rows of revision history per series")
    require(requests == [("UNRATE", 0), ("UNRATE", 2), ("GDPC1", 0), ("GDPC1", 2)], "Incorrect pagination")


def release_lineage(pit: PITAccessor, cutoff: pd.Timestamp) -> pd.DataFrame:
    keys = [spec.series_key for spec in SERIES]
    return pit.get_snapshot_multi(keys, cutoff).sort_values(["series_key", "obs_date"])


def check_effective_releases(pit: PITAccessor) -> list[list[str]]:
    before_first = release_lineage(pit, CUTOFFS[0] - pd.Timedelta(microseconds=1))
    require(before_first.empty, "A date-only release was eligible before midnight")
    first, before_second, second = [
        release_lineage(pit, cutoff) for cutoff in
        (CUTOFFS[0], CUTOFFS[1] - pd.Timedelta(microseconds=1), CUTOFFS[1])
    ]
    pd.testing.assert_frame_equal(first, before_second, check_exact=True)
    expected_clocks = [[CUTOFFS[0]] * 4, [CUTOFFS[0], CUTOFFS[1], CUTOFFS[0], CUTOFFS[1]]]
    for frame, clocks in zip((first, second), expected_clocks, strict=True):
        expected = [(key, obs, clock) for (key, obs), clock in zip(OBSERVATIONS, clocks, strict=True)]
        actual = list(frame[["series_key", "obs_date", "source_asof_utc"]].itertuples(index=False, name=None))
        require(actual == expected, "Incorrect selected observation identity or effective release")
    rows = pit.conn.execute(
        """
        SELECT series_key, obs_date, asof_utc,
            json_extract_string(meta_json, '$.source_meta.realtime_start')
        FROM pit_observations ORDER BY asof_utc, series_key, obs_date
        """
    ).fetchall()
    labels = [(key, pd.Timestamp(obs, tz="UTC"), pd.Timestamp(asof, tz="UTC"), label)
              for key, obs, asof, label in rows]
    expected_labels = [(key, obs, CUTOFFS[0], "2024-12-05") for key, obs in OBSERVATIONS]
    expected_labels.extend((key, obs, CUTOFFS[1], "2025-01-10") for key, obs in OBSERVATIONS[1::2])
    require(labels == expected_labels, "Provider vintage dates or their observation identities changed")
    return [[clock.isoformat() for clock in clocks] for clocks in expected_clocks]


def expected_panels(*, monthly_at_first: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    ends = pd.to_datetime(["2024-06-30", "2024-09-30", "2024-10-31", "2024-11-30"], utc=True)
    index = pd.MultiIndex.from_product([CUTOFFS, ends], names=["asof_date", "obs_date"])
    missing = float("nan")
    raw = pd.DataFrame({
        "unrate": [missing, missing, 4.0, monthly_at_first, missing, missing, 4.0, 6.0],
        "gdpc1": [100.0, 125.0, missing, missing, 100.0, 150.0, missing, missing],
    }, index=index)
    transformed = pd.DataFrame({
        "unrate": [missing, monthly_at_first - 4.0, missing, 2.0],
        "gdpc1": [25.0, missing, 50.0, missing],
    }, index=pd.MultiIndex.from_product([CUTOFFS, ends[[1, 3]]], names=index.names))
    return raw, transformed


def utc_microseconds(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    require(str(dates.tz) == "UTC", "Benchmark timestamps must be stored in UTC")
    normalized = dates.as_unit("us")
    require(normalized.as_unit(dates.unit).equals(dates), "Benchmark changed sub-microsecond timestamps")
    return normalized


def normalize_index(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.set_axis(frame.index.set_levels([utc_microseconds(level) for level in frame.index.levels]))


class BenchmarkRecipe:
    name = "nowcast-benchmark-replay"
    version = "1"

    def __init__(self, output: Path, *, corrected: bool = False, replay: bool = False):
        self.output = output
        self.corrected = corrected
        self.replay = replay

    def fit(self, pit: PITAccessor, spec: ReplaySpec) -> FitState:
        require(not self.replay, "Pinned replay attempted to refit")
        mean = pit.get_snapshot("unrate", spec.fit.through, start=spec.fit.start, end=spec.fit.end).mean()
        return FitState("unrate-training-mean", {"mean": float(mean)})

    def build(self, pit: PITAccessor, spec: ReplaySpec, state: FitState) -> pd.DataFrame:
        require(spec == SPEC, "Benchmark recipe pins did not survive manifest readback")
        require(not self.output.exists(), "Expected a new benchmark output directory")
        ctx = DataContext.from_adapters()
        ctx.pit = pit
        check_effective_releases(pit)
        pit_builder.build_and_export_benchmark_pit(ctx, list(SERIES), self.output, start=START, end=END)
        vintages = pd.read_parquet(self.output / "vintages.parquet")
        require(list(vintages) == ["asof_date"], "Unexpected benchmark vintages schema")
        require(isinstance(vintages["asof_date"].dtype, pd.DatetimeTZDtype),
                "Benchmark vintages must store a timezone-aware timestamp column")
        require(utc_microseconds(pd.DatetimeIndex(vintages["asof_date"])).tolist() == list(CUTOFFS),
                "Unexpected benchmark vintages")
        raw = pd.read_parquet(self.output / "data_raw.parquet")
        transformed = pd.read_parquet(self.output / "data_tf.parquet")
        expected_raw, expected_tf = expected_panels(monthly_at_first=5.5 if self.corrected else 5.0)
        for actual, expected in ((raw, expected_raw), (transformed, expected_tf)):
            pd.testing.assert_frame_equal(normalize_index(actual), normalize_index(expected), check_exact=True)
        require(
            state.state_id == "unrate-training-mean" and state.meta == {"mean": 4.75 if self.corrected else 4.5},
            "Unexpected fitted state",
        )
        return raw.join(transformed.add_suffix("_transformed")).assign(unrate_fit_mean=state.meta["mean"]).reset_index()


def run_benchmark(root: Path, working_store: Path) -> dict:
    archive = DatasetReplayStore(root / "archive")
    with duckdb.connect(str(working_store)) as conn:
        pit = PITAccessor(conn)
        ingest(pit, corrected=False)
        original_version = archive.capture_pit(pit, BOUNDS)
        original_recipe = BenchmarkRecipe(root / "original")
        pin, original = archive.record_dataset(original_version, SPEC, original_recipe)

        ingest(pit, corrected=True)
        current_version = archive.capture_pit(pit, BOUNDS)
        corrected_recipe = BenchmarkRecipe(root / "current", corrected=True)
        current_state = corrected_recipe.fit(pit, SPEC)
        current = corrected_recipe.build(pit, SPEC, current_state)
        require(original_version != current_version, "Correction did not change the recorded PIT version")
        require(not current.equals(original), "Current build did not see the correction")

    offline_archive = working_store.parent / "offline-archive"
    copytree(root / "archive", offline_archive)
    reader = DatasetReplayStore(offline_archive)
    offline_recipe = BenchmarkRecipe(root / "offline", replay=True)
    replayed = reader.replay_dataset(pin, offline_recipe)
    pd.testing.assert_frame_equal(replayed, original, check_exact=True)
    for filename in EXPORTS:
        pd.testing.assert_frame_equal(
            pd.read_parquet(original_recipe.output / filename),
            pd.read_parquet(offline_recipe.output / filename),
            check_exact=True,
        )

    manifest = reader.read_manifest(pin)
    fit = reader.read_manifest(manifest["fit_state"])
    pit_manifest = reader.read_manifest(original_version)
    require(manifest["pit_version"] == original_version and len(pit_manifest["acquisition_ids"]) == 2,
            "Missing recorded version or ALFRED acquisition linkage")
    require(fit["state"] == {"state_id": "unrate-training-mean", "meta": {"mean": 4.5}}, "Wrong fit readback")
    with reader.open_pit(original_version) as frozen:
        release_clocks = check_effective_releases(frozen)
    # Remove the version from the disposable copy. Keep the retained evidence intact.
    (offline_archive / "objects" / original_version).unlink()
    try:
        reader.replay_dataset(pin, BenchmarkRecipe(root / "missing", replay=True))
    except ReplayError as exc:
        require("unavailable" in str(exc) and not (root / "missing").exists(), "Missing pin did not fail closed")
    else:
        raise RuntimeError("Missing pin replay unexpectedly succeeded")

    return {
        "dataset_pin": pin, "pit_version": original_version, "current_pit_version": current_version,
        "fit_state_pin": manifest["fit_state"], "manifest": manifest,
        "fit_state": fit["state"], "pit_manifest": pit_manifest,
        "current_fit_state": {"state_id": current_state.state_id, "meta": current_state.meta},
        "selected_effective_releases": release_clocks, "benchmark_rows": len(original),
        "parquet_sha256": {
            phase: {name: hashlib.sha256((root / phase / name).read_bytes()).hexdigest() for name in EXPORTS}
            for phase in ("original", "current", "offline")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    args = parser.parse_args()

    wheel_hash = hashlib.sha256(args.wheel.read_bytes()).hexdigest()
    source_commit = args.wheel.with_name("SOURCE_COMMIT").read_text(encoding="ascii").strip()
    require(re.fullmatch(r"[0-9a-f]{40}", source_commit) is not None, "Missing valid candidate source commit")
    installed = installed_metadata(alfred, "steveya-alphaforge")
    require(installed.get("archive_info", {}).get("hashes", {}).get("sha256") == wheel_hash,
            "The installed Alphaforge distribution did not come from the supplied wheel")
    consumer = installed_metadata(pit_builder, "nowcast-data")
    require(consumer.get("vcs_info", {}).get("commit_id") == NOWCAST_COMMIT,
            "The installed nowcast-data consumer did not come from the declared commit")

    def reject_network(*_args, **_kwargs):
        raise RuntimeError("The offline acceptance gate attempted a network request")

    args.evidence_dir.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="alphaforge-nowcast-") as scratch, ExitStack() as offline:
        for api in ("socket.create_connection", "socket.socket.connect", "socket.socket.connect_ex", "requests.Session.request"):
            offline.enter_context(patch(api, reject_network))
        receipt = run_benchmark(args.evidence_dir, Path(scratch) / "current.duckdb")
    receipt.update({
        "candidate_distribution": version("steveya-alphaforge"), "candidate_wheel_sha256": wheel_hash,
        "candidate_source_commit": source_commit,
        "nowcast_commit": NOWCAST_COMMIT, "duckdb": duckdb.__version__, "pandas": pd.__version__,
    })
    receipt_path = args.evidence_dir / "nowcast-replay.json"
    with receipt_path.open("x", encoding="utf-8") as output:
        print(json.dumps(receipt, sort_keys=True, indent=2), file=output)
    print(f"Verified offline nowcast replay and correction readback. Receipt: {receipt_path}")


if __name__ == "__main__":
    main()
