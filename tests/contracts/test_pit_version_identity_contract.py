"""Golden clock cases on today's API and frozen images for future replay tests."""

import json
from hashlib import sha256
from shutil import copyfile

import duckdb
import pandas as pd
import pytest

from alphaforge import PITAccessor, ingest_fetch_result
from alphaforge.data.acquisition import build_acquisition_manifest, configured_source_id
from alphaforge.data.query import Query
from alphaforge.data.types import AcquisitionMetadata, FetchResult
from alphaforge.pit.exceptions import PITContractError
from alphaforge.time.calendar import TradingCalendar

OBS = pd.Timestamp("2025-01-01T00:00:00Z")
EARLIER_RELEASE = pd.Timestamp("2025-01-03T12:00:00Z")
FIRST_RECORDED_RELEASE = pd.Timestamp("2025-01-04T12:00:00Z")
LATER_RELEASE = pd.Timestamp("2025-01-06T12:00:00Z")
TICK = pd.Timedelta(microseconds=1)


def _frame(series, obs, clock, value):
    return pd.DataFrame({
        "series_key": [series], "obs_date": [obs], "asof_utc": [clock], "value": [value],
    })


def _write_revision(database, release, value, *acquisitions):
    frame = _frame("demo", OBS, release, value)
    result = FetchResult(
        frame, "fixture", "fixture.revisions", True, None,
        result_kind="revisions", availability_basis="release", availability_precision="timestamp",
        acquisitions=acquisitions,
    )
    with duckdb.connect(str(database)) as conn:
        assert ingest_fetch_result(PITAccessor(conn), result) == 1


def test_one_cutoff_can_select_different_values_from_different_store_states(
    tmp_path, equivalent_receipts
):
    current = tmp_path / "current.duckdb"
    original = tmp_path / "original.duckdb"
    before_correction = tmp_path / "before-correction.duckdb"
    baseline = tmp_path / "legacy-baseline.duckdb"

    first, second = (AcquisitionMetadata(entity="demo", manifest=m) for m in equivalent_receipts)
    _write_revision(current, FIRST_RECORDED_RELEASE, 100, first)
    copyfile(current, original)
    _write_revision(current, FIRST_RECORDED_RELEASE, 100, second)
    _write_revision(current, LATER_RELEASE, 110)
    _write_revision(current, EARLIER_RELEASE, 90)
    copyfile(current, before_correction)
    _write_revision(current, FIRST_RECORDED_RELEASE, 105)
    copyfile(current, baseline)
    # A correction after migration changes current state without changing the adopted baseline.
    _write_revision(current, FIRST_RECORDED_RELEASE, 107)

    cutoffs = (
        EARLIER_RELEASE - TICK,
        EARLIER_RELEASE,
        FIRST_RECORDED_RELEASE - TICK,
        FIRST_RECORDED_RELEASE,
        LATER_RELEASE,
    )
    readback = tmp_path / "readback.duckdb"
    for database, expected, acquisitions in (
        (original, [[], [], [], [100], [100]], [first.manifest.acquisition_id]),
        (before_correction, [[], [90], [90], [100], [110]], [second.manifest.acquisition_id]),
        (baseline, [[], [90], [90], [105], [110]], []),
        (current, [[], [90], [90], [107], [110]], []),
    ):
        copyfile(database, readback)
        with duckdb.connect(str(readback)) as conn:
            accessor = PITAccessor(conn)
            actual = [accessor.get_snapshot("demo", cutoff).tolist() for cutoff in cutoffs]
            assert actual == expected
            (raw_lineage,) = conn.execute(
                "SELECT meta_json FROM pit_observations WHERE series_key = ? AND asof_utc = ?",
                ["demo", FIRST_RECORDED_RELEASE.tz_localize(None)],
            ).fetchone()
            lineage = json.loads(raw_lineage)["fetch_result"]["acquisitions"]
            assert [item["manifest"]["acquisition_id"] for item in lineage] == acquisitions


@pytest.fixture
def equivalent_receipts():
    frame = _frame("demo", OBS, FIRST_RECORDED_RELEASE, 100)
    payload = b"demo,2025-01-01,2025-01-04T12:00:00Z,100"
    digest = sha256(payload).hexdigest()
    query = Query(table="fixture.revisions", columns=["value"], entities=["demo"])
    return [
        build_acquisition_manifest(
            frame, source="fixture", query=query, configuration=configured_source_id("fixture", "v1"),
            acquired_at=pd.Timestamp("2025-01-04T12:30:00Z") + pd.Timedelta(hours=offset),
            payload_sha256=digest, payload_kind="http_response", parser_version="fixture-v1",
            result_kind="revisions", retention="replaceable_cache",
            availability_basis="release", availability_precision="timestamp",
        )
        for offset in (0, 1)
    ]


def test_identical_payload_can_have_distinct_acquisition_identity(equivalent_receipts):
    first, second = equivalent_receipts
    assert first.payload_sha256 == second.payload_sha256
    assert first.configured_source_id == second.configured_source_id
    assert first.acquisition_id != second.acquisition_id
    assert first.acquired_at_utc < second.acquired_at_utc


def test_exact_midnight_close_has_a_different_boundary_from_a_date_label():
    calendar = TradingCalendar("synthetic-pacific", tz="America/Los_Angeles")
    label = calendar.sessions("2025-01-02", "2025-01-02")[0]
    close = calendar.session_close_utc(label)
    assert label == pd.Timestamp("2025-01-02T00:00:00Z")
    assert close == pd.Timestamp("2025-01-03T00:00:00Z")
    exact = FetchResult(
        _frame("exact", close, close, 10), "fixture", "fixture.exact", True, None,
        result_kind="revisions", availability_basis="release", availability_precision="timestamp",
    )
    dated = FetchResult(
        _frame("dated", label, close, 20), "fixture", "fixture.daily", True, None,
        result_kind="revisions", availability_basis="release", availability_precision="date",
    )
    retrieval = FetchResult(
        _frame("retrieval", label, close, 30), "fixture", "fixture.export", False, None,
        result_kind="observations", availability_basis="none", availability_precision="none",
    )

    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        with pytest.raises(PITContractError, match="next_day"):
            ingest_fetch_result(pit, dated)
        with pytest.raises(PITContractError, match="release-backed revisions"):
            ingest_fetch_result(pit, retrieval)
        assert ingest_fetch_result(pit, exact) == 1
        assert ingest_fetch_result(pit, dated, date_availability="next_day") == 1
        assert pit.get_snapshot("exact", close - TICK).empty
        exact_snapshot = pit.get_snapshot("exact", close)
        assert exact_snapshot.index.tolist() == [close]
        assert exact_snapshot.tolist() == [10]
        next_day = pd.Timestamp("2025-01-04T00:00:00Z")
        assert pit.get_snapshot("dated", next_day - TICK).empty
        dated_snapshot = pit.get_snapshot("dated", next_day)
        assert dated_snapshot.index.tolist() == [label]
        assert dated_snapshot.tolist() == [20]
        assert pit.get_snapshot("retrieval", next_day).empty
