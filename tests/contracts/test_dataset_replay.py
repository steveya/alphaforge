from __future__ import annotations

import socket
from dataclasses import replace
from unittest.mock import Mock

import duckdb
import pandas as pd
import pytest

from alphaforge import PITAccessor, ingest_fetch_result
from alphaforge.data.context import DataContext
from alphaforge.data.sources.alfred import ALFRED_REVISIONS, ALFREDRevisionAdapter
from alphaforge.features.realization import FitState
from alphaforge.pit.adapters.fred import FREDALFREDAdapter
from alphaforge.store.replay import DatasetReplayStore, PITReplayBounds, ReplayError, ReplaySpec


def utc(day: str) -> pd.Timestamp:
    return pd.Timestamp(day, tz="UTC")


BOUNDS = PITReplayBounds(("GDP",), utc("2024-09-30"), utc("2024-12-31"), utc("2025-01-25"))
SPEC = ReplaySpec(
    cutoffs=(utc("2025-01-11"), utc("2025-01-25")),
    fit=PITReplayBounds(("GDP",), utc("2024-09-30"), utc("2024-09-30"), utc("2024-11-02")),
    calendar_policy="UTC reference quarters aligned to quarter end",
    parameters={"series": "GDP"},
)


class NowcastRecipe:
    name = "nowcast-gdp"
    version = "1"

    def fit(self, pit, spec):
        assert pit.conn.execute("SELECT count(*) FROM pit_observations").fetchone() == (1,)
        training = pit.get_snapshot(spec.parameters["series"], spec.fit.through)
        assert training.index.tolist() == [utc("2024-09-30")]
        return FitState("gdp-mean", {"mean": float(training.mean())})

    def build(self, pit, spec, state):
        frames = []
        for cutoff in spec.cutoffs:
            panel = pit.build_snapshot_panel_long(
                [{"series_key": spec.parameters["series"], "freq": "Q"}],
                asof=cutoff,
                align="quarter_end",
            )
            frames.append(panel.assign(decision_cutoff=cutoff, feature=panel.value - state.meta["mean"]))
        return pd.concat(frames, ignore_index=True)


def ingest_fixture(pit, monkeypatch, *, december_first: str):
    rows = [
        {"date": "2024-09-30", "realtime_start": "2024-11-01",
         "realtime_end": "2025-01-24", "value": "90"},
        {"date": "2024-12-31", "realtime_start": "2025-01-10",
         "realtime_end": "2025-01-23", "value": december_first},
        {"date": "2024-12-31", "realtime_start": "2025-01-24",
         "realtime_end": "2025-01-24", "value": "110"},
    ]
    monkeypatch.setattr(
        FREDALFREDAdapter, "_request_with_retry",
        lambda *args: Mock(json=lambda: {"observations": rows, "offset": 0, "count": len(rows)}),
    )
    ctx = DataContext.from_adapters(ALFREDRevisionAdapter("fixture-key"))
    result = ctx.load(
        ALFRED_REVISIONS, columns=["value", "meta_json"], entities=["GDP"],
        start="2024-09-30", end="2024-12-31", asof="2025-01-24",
    )
    ingest_fetch_result(pit, result, date_availability="next_day")
    return result.acquisitions[0].manifest.acquisition_id


def test_offline_replay_rebuilds_pinned_nowcast_panel_after_same_release_correction(
    tmp_path, monkeypatch,
):
    archive = DatasetReplayStore(tmp_path / "archive")
    recipe = NowcastRecipe()
    with duckdb.connect(str(tmp_path / "live.duckdb")) as conn:
        pit = PITAccessor(conn)
        acquisition = ingest_fixture(pit, monkeypatch, december_first="100")
        version = archive.capture_pit(pit, BOUNDS)
        pin, original = archive.record_dataset(version, SPEC, recipe)

        corrected_acquisition = ingest_fixture(pit, monkeypatch, december_first="104")
        assert pit.get_snapshot("GDP", SPEC.cutoffs[0]).loc[utc("2024-12-31")] == 104
        current_version = archive.capture_pit(pit, BOUNDS)

    def prohibit_network(*args, **kwargs):
        pytest.fail("Replay contacted the network")

    monkeypatch.setattr(socket, "create_connection", prohibit_network)
    monkeypatch.setattr(socket.socket, "connect", prohibit_network)
    monkeypatch.setattr(FREDALFREDAdapter, "_request_with_retry", prohibit_network)
    verified = Mock(wraps=recipe)
    verified.name, verified.version = recipe.name, recipe.version
    verified.fit.side_effect = AssertionError("Replay refitted the state")

    # Reopen independently after closing the original database.
    reader = DatasetReplayStore(tmp_path / "archive")
    replayed = reader.replay_dataset(pin, verified)
    pd.testing.assert_frame_equal(original, replayed, check_exact=True)
    manifest = reader.read_manifest(pin)
    assert manifest["pit_version"] == version
    assert manifest["spec"]["calendar_policy"] == SPEC.calendar_policy
    assert manifest["recipe"] == {"name": "nowcast-gdp", "version": "1"}
    assert manifest["spec"]["cutoffs"] == [timestamp.isoformat() for timestamp in SPEC.cutoffs]
    assert [name for name, _ in manifest["output_schema"]] == list(original.columns)
    assert reader.read_manifest(version)["acquisition_ids"] == [acquisition]
    assert reader.read_manifest(current_version)["acquisition_ids"] == [corrected_acquisition]

    _, current = reader.record_dataset(current_version, SPEC, recipe)
    assert version != current_version
    assert original.value.tolist() == [90, 100, 90, 110]
    assert current.value.tolist() == [90, 104, 90, 110]
    assert original.feature.tolist() == [0, 10, 0, 20]
    assert original.source_asof_utc.tolist() == [
        utc("2024-11-02"), utc("2025-01-11"), utc("2024-11-02"), utc("2025-01-25"),
    ]


def test_distinct_fit_windows_retain_same_caller_state_id(tmp_path, monkeypatch):
    archive = DatasetReplayStore(tmp_path)
    recipe = NowcastRecipe()
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        ingest_fixture(pit, monkeypatch, december_first="100")
        version = archive.capture_pit(pit, BOUNDS)
    earlier, _ = archive.record_dataset(version, SPEC, recipe)
    # The same visible training rows and caller state ID still have distinct fit scopes.
    later_spec = replace(SPEC, fit=replace(SPEC.fit, through=utc("2024-11-03")))
    later, _ = archive.record_dataset(version, later_spec, recipe)
    earlier_state = archive.read_manifest(earlier)["fit_state"]
    later_state = archive.read_manifest(later)["fit_state"]
    assert earlier_state != later_state
    assert archive.read_manifest(earlier_state)["state"] == archive.read_manifest(later_state)["state"]
    pd.testing.assert_frame_equal(
        archive.replay_dataset(earlier, recipe), archive.replay_dataset(later, recipe),
    )


@pytest.mark.parametrize("failure", ["missing version", "tampered rows", "missing state", "changed recipe output"])
def test_replay_fails_closed(tmp_path, monkeypatch, failure):
    archive = DatasetReplayStore(tmp_path)
    recipe = NowcastRecipe()
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        ingest_fixture(pit, monkeypatch, december_first="100")
        version = archive.capture_pit(pit, BOUNDS)
    pin, original = archive.record_dataset(version, SPEC, recipe)
    manifest = archive.read_manifest(pin)
    rows = archive.read_manifest(version)["rows"]
    reader = Mock(wraps=recipe)
    reader.name, reader.version = recipe.name, recipe.version
    if failure == "missing version":
        (tmp_path / "objects" / version).unlink()
    elif failure == "tampered rows":
        (tmp_path / "objects" / rows).write_bytes(b"altered")
    elif failure == "missing state":
        (tmp_path / "objects" / manifest["fit_state"]).unlink()
    else:
        reader.build.return_value = original.assign(feature=99.0)

    with pytest.raises(ReplayError, match={
        "missing version": "unavailable", "tampered rows": "digest",
        "missing state": "unavailable", "changed recipe output": "canonical",
    }[failure]):
        archive.replay_dataset(pin, reader)
    reader.fit.assert_not_called()
    if failure != "changed recipe output":
        reader.build.assert_not_called()


@pytest.mark.parametrize("large_arrow_buffers", [False, True])
def test_capture_reads_committed_rows_and_preserves_empty_bounded_history(
    tmp_path, monkeypatch, large_arrow_buffers,
):
    archive = DatasetReplayStore(tmp_path)
    with duckdb.connect(str(tmp_path / "live.duckdb")) as conn:
        pit = PITAccessor(conn)
        ingest_fixture(pit, monkeypatch, december_first="100")
        conn.execute("SET arrow_large_buffer_size = ?", [large_arrow_buffers])
        conn.execute("BEGIN")
        conn.execute("UPDATE pit_observations SET value = 999")
        try:
            pin = archive.capture_pit(pit, BOUNDS)
            empty_pin = archive.capture_pit(pit, replace(BOUNDS, series_keys=("UNKNOWN",)))
            assert conn.execute("SELECT max(value) FROM pit_observations").fetchone() == (999.0,)
        finally:
            conn.execute("ROLLBACK")

    with archive.open_pit(pin) as frozen:
        assert frozen.get_snapshot("GDP", SPEC.cutoffs[0]).tolist() == [90, 100]
    with archive.open_pit(empty_pin) as empty:
        assert empty.get_snapshot("GDP", SPEC.cutoffs[0]).empty
    assert archive.read_manifest(empty_pin)["bounds"]["series_keys"] == ["UNKNOWN"]
    assert archive.read_manifest(empty_pin)["row_count"] == 0


def test_build_rejects_cutoffs_outside_capture_and_mismatched_recipe_version(tmp_path, monkeypatch):
    archive = DatasetReplayStore(tmp_path)
    recipe = NowcastRecipe()
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        ingest_fixture(pit, monkeypatch, december_first="100")
        version = archive.capture_pit(pit, BOUNDS)

    verifier = Mock(wraps=recipe)
    verifier.name, verifier.version = recipe.name, recipe.version
    with pytest.raises(ReplayError, match="exceed recorded PIT coverage"):
        archive.record_dataset(version, replace(SPEC, cutoffs=(utc("2025-01-26"),)), verifier)
    verifier.fit.assert_not_called()
    verifier.build.assert_not_called()

    pin, _ = archive.record_dataset(version, SPEC, recipe)
    verifier.version = "2"
    with pytest.raises(ReplayError, match="name or version"):
        archive.replay_dataset(pin, verifier)
    verifier.build.assert_not_called()


def test_replay_preserves_categorical_schema(tmp_path, monkeypatch):
    archive = DatasetReplayStore(tmp_path)

    class CategoricalRecipe(NowcastRecipe):
        def build(self, pit, spec, state):
            panel = super().build(pit, spec, state)
            return panel.assign(
                rank=pd.Categorical([1, 2, 1, 2], categories=[2, 1], ordered=True),
                regime=pd.Categorical(["fit", "test", "fit", "test"], ordered=True),
                timestamp=panel["source_asof_utc"].astype("datetime64[s, UTC]"),
            )

    recipe = CategoricalRecipe()
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        ingest_fixture(pit, monkeypatch, december_first="100")
        pin, original = archive.record_dataset(archive.capture_pit(pit, BOUNDS), SPEC, recipe)
    pd.testing.assert_frame_equal(archive.replay_dataset(pin, recipe), original, check_exact=True)


def test_record_rejects_columnless_output(tmp_path, monkeypatch):
    archive = DatasetReplayStore(tmp_path)
    recipe = Mock(wraps=NowcastRecipe())
    recipe.name, recipe.version = "no-output-columns", "1"
    recipe.build.return_value = pd.DataFrame(index=pd.RangeIndex(2))
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        ingest_fixture(pit, monkeypatch, december_first="100")
        version = archive.capture_pit(pit, BOUNDS)
    with pytest.raises(ReplayError, match="at least one"):
        archive.record_dataset(version, SPEC, recipe)
