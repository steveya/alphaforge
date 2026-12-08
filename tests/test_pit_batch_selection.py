from dataclasses import replace

import duckdb
import numpy as np
import pandas as pd
import pytest

from alphaforge import (
    PITAccessor,
    PITContractError,
    PITCutoff,
    PITObservationBounds,
    PITSelectionRequest,
    SnapshotSeriesSpec,
    align_pit_snapshot,
)
from alphaforge.pit.exceptions import PITValidationWarning
from alphaforge.store.replay import DatasetReplayStore, PITReplayBounds, ReplayError


def _at(day):
    return pd.Timestamp(f"2025-01-{day:02d}", tz="UTC")


def _request(request_id="score", *, cutoff=None, bounds=None, policy="latest", observations="all"):
    return PITSelectionRequest(
        request_id=request_id,
        series=SnapshotSeriesSpec("score", release_policy=policy),
        cutoff=PITCutoff(_at(10)) if cutoff is None else cutoff,
        observation_bounds=PITObservationBounds(_at(1), _at(5)) if bounds is None else bounds,
        observations=observations,
    )


def _events():
    return pd.DataFrame({
        "series_key": ["score"] * 4,
        "obs_date": [_at(1), _at(1), _at(1), _at(5)],
        "asof_utc": [_at(3), _at(4), _at(6), _at(7)],
        "release_time_utc": [_at(2), _at(4), _at(6), _at(7)],
        "revision_id": ["early", "withdrawn", "revised", "newest"],
        "source": ["fixture"] * 4,
        "meta_json": ['{"fetch_result":{"acquisitions":[{"manifest":{"acquisition_id":"fixture-a"}}]}}'] + [None] * 3,
        "value": [1.0, None, 6.0, 7.0],
    })


def _ingest(pit):
    with pytest.warns(PITValidationWarning, match="null_required_rows"):
        pit.upsert_pit_observations(_events(), strict="warn")


def test_batched_queries_match_independent_rows_and_request_states():
    requests = [
        _request("no-rank", policy={"mode": "rank", "rank": 2}, observations="latest_observation"),
        _request("exact-rank", bounds=PITObservationBounds(_at(5), _at(5)), policy={"mode": "rank", "rank": 2}),
        _request("strict-before", cutoff=PITCutoff(_at(4), "exclusive")),
        _request("withdrawn", cutoff=PITCutoff(_at(4) + pd.Timedelta(nanoseconds=1), "exclusive")),
        _request("off-grid-horizon", policy={"mode": "horizon", "horizon": "3 days 1 ns"}),
        _request("earliest", policy="first"),
        _request("repeat"), _request("repeat-again"),
        _request("empty", cutoff=PITCutoff(_at(2))),
    ]
    expected_revisions = [[], [], ["early"], ["withdrawn"], ["withdrawn", "newest"],
                          ["early", "newest"], ["revised", "newest"], ["revised", "newest"], []]
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        _ingest(pit)
        result = pit.select_slices(requests)

    assert result.pit_pin is None
    assert result.requests["request_id"].tolist() == [r.request_id for r in requests]
    assert result.requests["outcome"].tolist() == [
        "rank_unavailable", "rank_unavailable", "matched", "matched", "matched",
        "matched", "matched", "matched", "no_match",
    ]
    assert result.requests["row_count"].tolist() == [len(ids) for ids in expected_revisions]
    assert result.requests.iloc[0]["candidate_observation"] == _at(5)
    assert pd.isna(result.requests.iloc[1]["candidate_observation"])
    assert result.rows["request_id"].tolist() == [
        request.request_id for request, ids in zip(requests, expected_revisions, strict=True) for _ in ids
    ]
    oracle = _events().set_index("revision_id")
    assert result.rows["revision_id"].tolist() == [identity for ids in expected_revisions for identity in ids]
    for row in result.rows.itertuples(index=False):
        source = oracle.loc[row.revision_id]
        assert row.source_obs_date == source["obs_date"] and row.source_asof_utc == source["asof_utc"]
        assert row.release_time_utc == source["release_time_utc"] and row.source == "fixture"
        assert (pd.isna(row.value) and pd.isna(source["value"])) or row.value == source["value"]
        assert (pd.isna(row.meta_json) and pd.isna(source["meta_json"])) or row.meta_json == source["meta_json"]


def test_pinned_queries_keep_original_rows_and_reject_scope_or_corruption(tmp_path):
    store = DatasetReplayStore(tmp_path)
    request = _request()
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        _ingest(pit)
        pin = store.capture_pit(pit, PITReplayBounds(("score",), _at(1), _at(5), _at(10)))
        conn.begin()
        pit.upsert_pit_observations(_events().iloc[[-1]].assign(value=88.0))
        assert pit.select_slices([request]).rows["value"].tolist() == [6.0, 7.0]
        conn.commit()
        assert pit.select_slices([request]).rows["value"].tolist() == [6.0, 88.0]

    archived = store.select_slices(pin, [request])
    assert archived.pit_pin == pin and archived.rows["value"].tolist() == [6.0, 7.0]
    assert store.select_slices(pin, []).pit_pin == pin
    with pytest.raises(ReplayError, match="coverage"):
        store.select_slices(pin, [replace(request, cutoff=PITCutoff(_at(11)))])
    with pytest.raises(ReplayError, match="coverage"):
        store.select_slices(pin, [replace(request, observation_bounds=PITObservationBounds(_at(1), _at(6)))])
    with pytest.raises(ReplayError, match="coverage"):
        store.select_slices(pin, [replace(request, series=SnapshotSeriesSpec("other"))])
    with pytest.raises(ReplayError, match="unavailable"):
        store.select_slices("0" * 64, [])
    row_pin = store.read_manifest(pin)["rows"]
    with (tmp_path / "objects" / row_pin).open("ab") as handle:
        handle.write(b"corruption")
    with pytest.raises(ReplayError, match="digest"):
        store.select_slices(pin, [request])


def test_batch_validates_ids_bounds_and_empty_schema():
    request = _request()
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        empty = pit.select_slices([])
        assert empty.rows.empty and empty.requests.empty
        assert str(empty.rows["source_obs_date"].dt.tz) == "UTC"
        assert str(empty.requests["row_count"].dtype) == "int64"
        with pytest.raises(PITContractError, match="unique"):
            pit.select_slices([request, request])
        with pytest.raises(PITContractError, match="both"):
            pit.select_slices([replace(request, observation_bounds=None)])
        anchored = replace(
            request,
            series=SnapshotSeriesSpec("score", start_ref="2025-01", end_ref="2025-01", freq="M", obs_date_anchor="start"),
        )
        with pytest.raises(PITContractError, match="either"):
            pit.select_slices([anchored])
        _ingest(pit)
        result = pit.select_slices([replace(anchored, observation_bounds=None)])
        assert result.rows["revision_id"].tolist() == ["revised"]
        assert result.rows.dtypes.equals(empty.rows.dtypes)
        assert result.requests.dtypes.equals(empty.requests.dtypes)


def test_batch_and_pin_follow_the_callers_schema_and_reject_temp_shadow(tmp_path):
    store = DatasetReplayStore(tmp_path)
    request = _request()
    bounds = PITReplayBounds(("score",), _at(1), _at(5), _at(10))
    frame = _events().iloc[[0]]
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        pit.upsert_pit_observations(frame)
        conn.execute('CREATE SCHEMA "market.alt"')
        conn.execute("SET search_path = ?", ['"market.alt",main'])
        alternative = PITAccessor(conn)
        alternative.upsert_pit_observations(frame.assign(value=23.0))
        assert alternative.get_snapshot("score", request.cutoff.at).tolist() == [23.0]
        conn.execute("SELECT unnest([1, 2])")
        assert conn.fetchone() == (1,)
        try:
            conn.sql("SELECT 1").fetchall()
        except getattr(duckdb, "ResourceInUseException", ()):
            with pytest.raises(PITContractError, match="Finish reading pending DuckDB results"):
                alternative.select_slices([request])
            with pytest.raises(PITContractError, match="Finish reading pending DuckDB results"):
                store.capture_pit(alternative, bounds)
        else:
            assert alternative.select_slices([request]).rows["value"].tolist() == [23.0]
            pending_pin = store.capture_pit(alternative, bounds)
            assert store.select_slices(pending_pin, [request]).rows["value"].tolist() == [23.0]
        assert conn.fetchall() == [(2,)]
        assert alternative.select_slices([request]).rows["value"].tolist() == [23.0]
        pin = store.capture_pit(alternative, bounds)
        assert store.select_slices(pin, [request]).rows["value"].tolist() == [23.0]

        conn.execute("CREATE TEMP TABLE PIT_OBSERVATIONS AS SELECT * FROM main.pit_observations")
        with pytest.raises(PITContractError, match="temporary shadow"):
            alternative.select_slices([request])


def test_batch_checks_outside_Python_timestamp_domain_and_preserves_mixed_precision():
    unsupported = pd.Timestamp(np.datetime64("10000-01-01", "us"), tz="UTC")
    with pytest.raises(PITContractError, match="years 1 through 9999"):
        PITCutoff(unsupported)
    with pytest.raises(PITContractError, match="years 1 through 9999"):
        PITObservationBounds(_at(1), unsupported)

    tick = _at(4) + pd.Timedelta(nanoseconds=1)
    far = pd.Timestamp("2300-01-01", tz="UTC")
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        _ingest(pit)
        result = pit.select_slices([
            _request("nanosecond", cutoff=PITCutoff(tick, "exclusive")),
            _request("later", cutoff=PITCutoff(far)),
        ])
    assert result.requests["cutoff"].tolist() == [tick, far]
    assert result.rows["cutoff"].tolist() == [tick, far, far]


def test_bounded_currency_scores_match_serial_selection_and_freshness():
    cutoff = _at(10)
    age = pd.Timedelta(days=5)
    start = cutoff - age
    keys = ["fresh", "stale", "future", "withdrawn"]
    frame = pd.DataFrame({
        "series_key": keys,
        "obs_date": [start, start - pd.Timedelta(microseconds=1), _at(6), _at(6)],
        "asof_utc": [_at(8), _at(9), _at(11), _at(9)],
        "value": [1.0, 2.0, 3.0, None],
    })
    requests = [
        PITSelectionRequest(
            request_id=key, series=SnapshotSeriesSpec(key), cutoff=PITCutoff(cutoff),
            observation_bounds=PITObservationBounds(start, cutoff), observations="latest_observation",
        ) for key in keys
    ]
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        with pytest.warns(PITValidationWarning, match="null_required_rows"):
            pit.upsert_pit_observations(frame, strict="warn")
        result = pit.select_slices(requests)
        bounded = pit.get_snapshot_multi(keys, cutoff, start=start, end=cutoff)
        available = pit.get_snapshot_multi(keys, cutoff)

    assert result.requests["outcome"].tolist() == ["matched", "no_match", "no_match", "matched"]
    assert result.rows["series_key"].tolist() == bounded["series_key"].tolist()
    assert result.rows["source_asof_utc"].tolist() == bounded["source_asof_utc"].tolist()
    assert result.rows["value"].fillna(-1.0).tolist() == bounded["value"].fillna(-1.0).tolist()
    states = []
    for key in keys:
        aligned = align_pit_snapshot(
            available.loc[available["series_key"] == key], pd.DatetimeIndex([cutoff]),
            snapshot_asof=cutoff, max_staleness=age,
        )
        states.append(aligned.iloc[0]["alignment_status"])
    assert states == ["matched", "stale", "no_prior", "missing"]


@pytest.mark.parametrize("days", [146000, 10**9])
def test_horizon_wider_than_nanosecond_duration_range(days):
    observation = pd.Timestamp("1800-01-01", tz="UTC")
    release = pd.Timestamp("1999-01-01", tz="UTC")
    request = _request(
        cutoff=PITCutoff(release), bounds=PITObservationBounds(observation, observation),
        policy={"mode": "horizon", "horizon": pd.Timedelta(np.timedelta64(days, "D"))},
    )
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        pit.upsert_pit_observations(pd.DataFrame({
            "series_key": ["score"], "obs_date": [observation], "asof_utc": [release], "value": [5.0],
        }))
        assert pit.select_slices([request]).rows["value"].tolist() == [5.0]
