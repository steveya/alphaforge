import json
import traceback
from datetime import date
from unittest.mock import Mock

import duckdb
import pandas as pd
import pytest
import requests

from alphaforge import PITAccessor, ingest_fetch_result
from alphaforge.data.context import DataContext
from alphaforge.data.contracts import DataFetchError
from alphaforge.data.query import Query
from alphaforge.data.sources.alfred import ALFRED_REVISIONS, ALFREDRevisionAdapter
from alphaforge.data.sources.fred import FREDSourceAdapter
from alphaforge.pit.adapters.fred import FREDALFREDAdapter
from alphaforge.pit.exceptions import PITContractError, PITValidationError, SourceFetchError


def observation(start, end, value, *, day="2024-12-01"):
    return dict(date=day, realtime_start=start, realtime_end=end, value=value)


def revisions_query(**changes):
    fields = dict(
        table=ALFRED_REVISIONS, columns=["value", "meta_json"], entities=["GDP"],
        start="2024-12-01", end="2024-12-01", asof="2025-02-15",
    )
    return Query(**(fields | changes))


def install_provider(monkeypatch, rows):
    requests = []

    def request(self, url, params):
        requests.append((url, params.copy()))
        if url.endswith("/series/vintagedates"):
            data = {"vintage_dates": ["2025-01-10", "2025-01-20"]}
        elif params["realtime_start"] == params["realtime_end"]:
            day = params["realtime_start"]
            value = "110" if day >= "2025-01-20" else "100"
            data = {"observations": [observation(day, day, value)]}
        else:
            offset = int(params.get("offset", 0))
            data = {"observations": rows[offset:offset + 2], "count": len(rows), "offset": offset}
        return Mock(json=Mock(return_value=data))

    monkeypatch.setattr(FREDALFREDAdapter, "_request_with_retry", request)
    return requests


def test_paginated_revision_history_matches_selected_snapshots(monkeypatch):
    earlier = observation("2025-01-10", "2025-01-19", "100")
    later = observation("2025-01-20", "9999-12-31", "110")
    requests = install_provider(monkeypatch, [later, earlier, earlier])
    revision_adapter = ALFREDRevisionAdapter("fixture-key")
    ctx = DataContext.from_adapters(revision_adapter, FREDSourceAdapter("fixture-key"))

    query = revisions_query()
    result = ctx.fetch(query)
    assert result.result_kind == "revisions"
    assert result.availability_basis == "release" and result.availability_precision == "date"
    assert result.snapshot_asof is None
    assert result.data.value.tolist() == [100, 110]
    assert result.data.asof_utc.map(lambda ts: ts.date().isoformat()).tolist() == [
        "2025-01-10", "2025-01-20",
    ]
    assert len(requests) == 2
    params = requests[1][1]
    assert params["offset"] == "2"
    assert params["observation_start"] == params["observation_end"] == "2024-12-01"
    assert params["realtime_start"] == "1776-07-04"
    assert params["realtime_end"] == "2025-02-15"
    assert params["output_type"] == "1"
    manifest = result.acquisitions[0].manifest
    assert manifest is not None and manifest.row_count == 2 and manifest.retention == "none"
    assert manifest.requested_asof == "2025-02-15T00:00:00+00:00"
    assert json.loads(result.data.meta_json.iloc[-1])["realtime_end"] == "2025-02-15"

    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        assert ingest_fetch_result(pit, result, date_availability="next_day") == 2
        assert pit.get_snapshot("GDP", pd.Timestamp("2025-01-10T23:59:59Z")).empty
        for day, value in [("2025-01-10", 100), ("2025-01-19", 100), ("2025-01-20", 110)]:
            snapshot = ctx.load("macro.fred", columns=["value"], entities=["GDP"], asof=day)
            effective_cutoff = pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=1)
            assert snapshot.result_kind == "snapshot"
            assert snapshot.data.value.tolist() == pit.get_snapshot("GDP", effective_cutoff).tolist() == [value]


def test_absences_and_explicit_withdrawals_keep_distinct_semantics(monkeypatch):
    install_provider(monkeypatch, [
        observation("2025-01-01", "2025-01-09", "."),
        observation("2025-01-10", "2025-01-19", "100"),
        observation("2025-01-20", "9999-12-31", "."),
    ])
    result = ALFREDRevisionAdapter("fixture-key").fetch(revisions_query())
    assert len(result.data) == 2
    assert result.data.value.iloc[0] == 100 and pd.isna(result.data.value.iloc[1])
    assert pd.isna(result.as_timeseries(asof=pd.Timestamp("2025-01-20")).iloc[0])
    with duckdb.connect() as conn:
        with pytest.raises(PITValidationError):
            ingest_fetch_result(PITAccessor(conn), result, date_availability="next_day")
        assert conn.execute("SELECT count(*) FROM pit_observations").fetchone()[0] == 0


@pytest.mark.parametrize("rows", [
    [observation("2025-01-10", "2025-01-19", "100")],
    [observation("2025-01-10", "9999-12-31", "100"), observation("2025-01-10", "9999-12-31", "101")],
    [observation("2025-01-10", "2025-01-20", "100"), observation("2025-01-20", "9999-12-31", "101")],
    [observation("2025-01-10", "9999-12-31", "invalid")],
    [observation("2025-02-16", "9999-12-31", "100")],
])
def test_unverifiable_revision_periods_fail(monkeypatch, rows):
    install_provider(monkeypatch, rows)
    with pytest.raises(DataFetchError, match="ALFRED revision acquisition failed"):
        ALFREDRevisionAdapter("fixture-key").fetch(revisions_query())


@pytest.mark.parametrize("changes", [{"asof": None}, {"start": None}, {"end": "2024-12-01T15:00Z"}])
def test_unbounded_or_intraday_requests_fail_before_io(monkeypatch, changes):
    requests = install_provider(monkeypatch, [])
    with pytest.raises(ValueError, match="UTC date"):
        ALFREDRevisionAdapter("fixture-key").fetch(revisions_query(**changes))
    assert not requests


def test_date_history_requires_explicit_ingestion_policy(monkeypatch):
    install_provider(monkeypatch, [observation("2025-01-10", "9999-12-31", "100")])
    result = ALFREDRevisionAdapter("fixture-key").fetch(revisions_query())
    with duckdb.connect() as conn:
        with pytest.raises(PITContractError, match="next_day"):
            ingest_fetch_result(PITAccessor(conn), result)


@pytest.mark.parametrize("last_page", [
    {"count": 2, "offset": 1, "observations": []},
    {"count": 1, "offset": 1, "observations": []},
    {"count": 2, "offset": 0, "observations": [{}]},
    {"offset": 1, "observations": [{}]},
])
def test_incomplete_pagination_raises(monkeypatch, last_page):
    first_page = {
        "count": 2, "offset": 0,
        "observations": [observation("2025-01-10", "9999-12-31", "100")],
    }
    pages = iter([first_page, last_page])
    monkeypatch.setattr(
        FREDALFREDAdapter, "_request_with_retry", lambda *_: Mock(json=lambda: next(pages)),
    )
    with pytest.raises(DataFetchError, match="ALFRED revision acquisition failed"):
        ALFREDRevisionAdapter("fixture-key").fetch(revisions_query())


def test_revision_projection_and_order_with_multiple_entities(monkeypatch):
    install_provider(monkeypatch, [observation("2025-01-10", "9999-12-31", "100")])
    result = ALFREDRevisionAdapter("fixture-key").fetch(
        revisions_query(entities=["GDP", "CPI", "GDP"], columns=["value"]),
    )
    assert list(result.data) == ["series_key", "obs_date", "asof_utc", "value"]
    assert result.data.series_key.tolist() == ["CPI", "GDP"]
    assert [item.entity for item in result.acquisitions] == ["GDP", "CPI"]


def test_low_level_revision_transport_hides_api_key(monkeypatch):
    api_key = "fixture-key"

    def request(self, url, params):
        raise requests.HTTPError(f"401 for {url}?api_key={params['api_key']}")

    monkeypatch.setattr(FREDALFREDAdapter, "_request_with_retry", request)
    with pytest.raises(SourceFetchError) as failure:
        FREDALFREDAdapter(api_key).fetch_revision_periods(
            "GDP", start=date(2024, 12, 1), end=date(2024, 12, 1), through=date(2025, 2, 15),
        )
    assert api_key not in "".join(traceback.format_exception(failure.value))
    with pytest.raises(DataFetchError, match="ALFRED revision acquisition failed") as failure:
        ALFREDRevisionAdapter(api_key).fetch(revisions_query())
    assert api_key not in "".join(traceback.format_exception(failure.value))
