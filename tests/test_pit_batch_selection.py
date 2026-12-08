from dataclasses import replace

import duckdb
import pandas as pd
import pytest

from alphaforge import (
    PITAccessor,
    PITContractError,
    PITCutoff,
    PITObservationBounds,
    PITSelectionRequest,
    SnapshotSeriesSpec,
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
