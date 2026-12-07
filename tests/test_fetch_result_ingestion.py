"""Explicit durable ingestion requires release provenance and complete results."""

import json
from dataclasses import replace

import duckdb
import pandas as pd
import pytest

from alphaforge.data.types import AcquisitionMetadata, FetchFailure, FetchResult
from alphaforge.pit.accessor import PITAccessor
from alphaforge.pit.exceptions import PITContractError, PITValidationError
from alphaforge.pit.ingestion import ingest_fetch_result


@pytest.fixture
def pit():
    conn = duckdb.connect(":memory:")
    yield PITAccessor(conn)
    conn.close()


def _result():
    frame = pd.DataFrame({
        "series_key": ["raw.x", "raw.x"],
        "obs_date": pd.to_datetime(["2025-01-01"] * 2, utc=True),
        "asof_utc": pd.to_datetime(["2025-01-02T09:00Z", "2025-01-03T15:00Z"]),
        "value": [1.0, 2.0],
        "source": ["provider.endpoint"] * 2,
        "meta_json": ['{"upstream": "kept"}'] * 2,
    })
    return FetchResult(
        frame, "provider", "macro.demo", True, None,
        result_kind="revisions", availability_basis="release", availability_precision="timestamp",
        requested_entities=("raw.x",),
        acquisitions=(AcquisitionMetadata(entity="raw.x", asof=pd.Timestamp("2025-01-04", tz="UTC")),),
    )


def _row_count(pit):
    return pit.conn.execute("SELECT COUNT(*) FROM pit_observations").fetchone()[0]


def test_explicit_ingestion_preserves_release_instants_and_provenance(pit):
    result = _result()
    original = result.data.copy(deep=True)
    assert ingest_fetch_result(pit, result, series_key_map={"raw.x": "canonical.x"}) == 2
    assert pit.get_snapshot("canonical.x", pd.Timestamp("2025-01-02T08:59Z")).empty
    assert pit.get_snapshot("canonical.x", pd.Timestamp("2025-01-02T09:00Z")).iloc[0] == 1.0
    assert pit.get_snapshot("canonical.x", pd.Timestamp("2025-01-03T15:00Z")).iloc[0] == 2.0
    row = pit.conn.execute("SELECT source, meta_json FROM pit_observations LIMIT 1").fetchone()
    assert row[0] == "provider.endpoint"
    payload = json.loads(row[1])
    assert payload["fetch_result"]["source"] == "provider"
    assert payload["fetch_result"]["dataset"] == "macro.demo"
    assert payload["fetch_result"]["original_series_key"] == "raw.x"
    assert payload["source_meta"] == {"upstream": "kept"}
    assert payload["fetch_result"]["acquisitions"][0]["entity"] == "raw.x"
    pd.testing.assert_frame_equal(result.data, original)
    assert ingest_fetch_result(pit, result, series_key_map={"raw.x": "canonical.x"}) == 2
    assert _row_count(pit) == 2


@pytest.mark.parametrize("changes", [
    {"result_kind": None},
    {"result_kind": "snapshot", "availability_basis": "snapshot"},
    {"result_kind": "observations", "is_pit": False},
    {"availability_basis": "none"},
    {"availability_precision": "none"},
    {"failures": (FetchFailure("raw.y", "fetch failed"),)},
])
def test_unsupported_guarantees_are_rejected_without_writes(pit, changes):
    with pytest.raises(PITContractError):
        ingest_fetch_result(pit, replace(_result(), **changes))
    assert _row_count(pit) == 0


def test_date_availability_requires_explicit_conservative_policy(pit):
    result = _result()
    frame = result.data.copy()
    frame["asof_utc"] = frame["asof_utc"].dt.normalize()
    result = replace(result, data=frame, availability_precision="date")
    with pytest.raises(PITContractError, match="date_availability"):
        ingest_fetch_result(pit, result)
    assert _row_count(pit) == 0
    assert ingest_fetch_result(pit, result, date_availability="next_day") == 2
    assert pit.get_snapshot("raw.x", pd.Timestamp("2025-01-02T23:59:59Z")).empty
    assert pit.get_snapshot("raw.x", pd.Timestamp("2025-01-03T00:00Z")).iloc[0] == 1.0
    payload = json.loads(pit.conn.execute("SELECT meta_json FROM pit_observations ORDER BY asof_utc").fetchone()[0])
    assert payload["fetch_result"]["date_availability"] == "next_day"
    assert payload["fetch_result"]["source_asof_utc"] == "2025-01-02T00:00:00+00:00"


def test_mapping_collisions_and_missing_mapping_entries_are_rejected(pit):
    result = _result()
    frame = result.data.copy()
    frame.loc[1, "series_key"] = "raw.y"
    result = replace(result, data=frame)
    for mapping in ({"raw.x": "X"}, {"raw.x": "X", "raw.y": "X"}):
        with pytest.raises(PITContractError, match="mapping"):
            ingest_fetch_result(pit, result, series_key_map=mapping)
        assert _row_count(pit) == 0


def test_invalid_rows_fail_before_any_durable_write(pit):
    result = _result()
    frame = result.data.copy()
    frame.loc[1, "value"] = float("nan")
    with pytest.raises(PITValidationError):
        ingest_fetch_result(pit, replace(result, data=frame))
    assert _row_count(pit) == 0


def test_timestamp_precision_does_not_silently_invent_a_timezone(pit):
    result = _result()
    frame = result.data.copy()
    frame["asof_utc"] = frame["asof_utc"].dt.tz_localize(None)
    with pytest.raises(PITValidationError, match="naive_asof"):
        ingest_fetch_result(pit, replace(result, data=frame))
    assert _row_count(pit) == 0


def test_durable_ingestion_rejects_unrepresentable_release_instants(pit):
    result = _result()
    frame = result.data.copy()
    frame["asof_utc"] = frame["asof_utc"].astype("datetime64[ns, UTC]")
    frame.loc[0, "asof_utc"] += pd.Timedelta(nanoseconds=123)
    with pytest.raises(PITValidationError, match="microseconds"):
        ingest_fetch_result(pit, replace(result, data=frame))
    assert _row_count(pit) == 0


def test_empty_ingestion_requires_schema_and_does_not_write(pit):
    with pytest.raises(PITContractError, match="columns"):
        ingest_fetch_result(pit, replace(_result(), data=pd.DataFrame()))
    assert ingest_fetch_result(pit, replace(_result(), data=_result().data.iloc[:0])) == 0
    assert _row_count(pit) == 0


def test_ingestion_records_registration_alias_and_cache_namespace(pit):
    result = replace(
        _result(), adapter_name="custom_provider",
        acquisitions=(AcquisitionMetadata(entity="raw.x", cache_namespace="config-a"),),
    )
    ingest_fetch_result(pit, result)
    payload = json.loads(pit.conn.execute("SELECT meta_json FROM pit_observations LIMIT 1").fetchone()[0])
    assert payload["fetch_result"]["adapter_name"] == "custom_provider"
    assert payload["fetch_result"]["acquisitions"][0]["cache_namespace"] == "config-a"
