"""Phase 5 – FREDAdapter: SourceAdapter wrapping FREDALFREDAdapter.

TDD: tests written BEFORE implementation.
Uses mocked HTTP to avoid real API calls.
"""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import duckdb
import pandas as pd
import pytest

from alphaforge import PITAccessor, ingest_fetch_result
from alphaforge.data.adapter import SourceAdapter
from alphaforge.data.query import Query
from alphaforge.pit.adapters.fred import FREDALFREDAdapter
from alphaforge.pit.exceptions import PITContractError, SourceFetchError
from alphaforge.pit.observation import SeriesMetadata

# ---------------------------------------------------------------------------
# Mock FRED API responses
# ---------------------------------------------------------------------------

VINTAGES_RESPONSE = {
    "vintage_dates": [
        "2025-01-30",
        "2025-02-28",
        "2025-03-28",
    ]
}

OBSERVATIONS_RESPONSE = {
    "observations": [
        {
            "date": "2024-10-01",
            "value": "23595.1",
            "realtime_start": "2025-01-30",
            "realtime_end": "2025-02-27",
        },
        {
            "date": "2024-07-01",
            "value": "23223.1",
            "realtime_start": "2025-01-30",
            "realtime_end": "2025-02-27",
        },
        {
            "date": "2024-04-01",
            "value": ".",
            "realtime_start": "2025-01-30",
            "realtime_end": "2025-02-27",
        },
    ]
}


class MockResponse:
    def __init__(self, data):
        self.status_code = 200
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def _mock_request_with_retry(self_or_url, url_or_params=None, params=None, **kwargs):
    """Mock for FREDALFREDAdapter._request_with_retry(url, params)."""
    # Handle both bound (self, url, params) and unbound (url, params) calls
    if isinstance(self_or_url, str):
        actual_url = self_or_url
    else:
        actual_url = url_or_params
    if "vintagedates" in actual_url:
        return MockResponse(VINTAGES_RESPONSE)
    return MockResponse(OBSERVATIONS_RESPONSE)


def test_fred_provider_reads_all_pages_and_retains_vintage_identity(monkeypatch):
    fred = FREDALFREDAdapter(api_key="test_key")
    calls = []

    def request(url, params):
        offset = int(params.get("offset", 0))
        is_vintage_list = url.endswith("/vintagedates")
        calls.append((is_vintage_list, offset))
        if is_vintage_list:
            dates = ["2025-01-30", "2025-02-28"]
            return MockResponse({"count": 2, "offset": offset, "vintage_dates": dates[offset:offset + 1]})
        observations = OBSERVATIONS_RESPONSE["observations"][:2]
        return MockResponse({"count": 2, "offset": offset, "observations": observations[offset:offset + 1]})

    monkeypatch.setattr(fred, "_request_with_retry", request)
    metadata = SeriesMetadata("canonical.gdp", "US", "FRED", "GDP", "Q", "ALFRED_REALTIME",
                              units="USD", seasonal_adjustment="SA")
    cutoff = date(2025, 2, 15)
    rows = fred.fetch_asof("GDP", cutoff, metadata=metadata)

    assert calls == [(True, 0), (True, 1), (False, 0), (False, 1)]
    assert [row.obs_date for row in rows] == [date(2024, 10, 1), date(2024, 7, 1)]
    assert all(row.series_key == "canonical.gdp" and row.frequency == "Q" for row in rows)
    assert all(row.units == "USD" and row.seasonal_adjustment == "SA" for row in rows)
    assert all(row.asof_date == cutoff and row.vintage_date == date(2025, 1, 30) for row in rows)
    assert all(row.realtime_start == date(2025, 1, 30) and row.realtime_end == date(2025, 2, 27) for row in rows)

    vintages = fred.list_vintages("GDP")
    vintages.clear()
    assert fred.list_vintages("GDP") == [date(2025, 1, 30), date(2025, 2, 28)]


def test_fred_provider_rejects_rows_outside_requested_realtime_period(monkeypatch):
    fred = FREDALFREDAdapter(api_key="test_key")

    def request(url, params):
        if url.endswith("/vintagedates"):
            return MockResponse(VINTAGES_RESPONSE)
        row = {**OBSERVATIONS_RESPONSE["observations"][0], "realtime_start": "2025-02-16"}
        return MockResponse({"observations": [row]})

    monkeypatch.setattr(fred, "_request_with_retry", request)
    with pytest.raises(SourceFetchError, match="outside the requested real-time period"):
        fred.fetch_asof("GDP", date(2025, 2, 15))


@pytest.fixture
def adapter(tmp_path):
    from alphaforge.data.sources.fred import FREDSourceAdapter

    conn = duckdb.connect(str(tmp_path / "cache.duckdb"))
    return FREDSourceAdapter(api_key="test_key", cache_conn=conn)


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


class TestFREDAdapterProtocol:
    def test_is_source_adapter(self, adapter):
        assert isinstance(adapter, SourceAdapter)

    def test_source_name(self, adapter):
        assert adapter.source_name == "fred"

    def test_datasets(self, adapter):
        # FRED serves many datasets — but at minimum marks itself for macro
        assert isinstance(adapter.datasets, frozenset)
        assert len(adapter.datasets) > 0


# ---------------------------------------------------------------------------
# Fetch with mocked HTTP
# ---------------------------------------------------------------------------


class TestFREDAdapterFetch:
    @patch("alphaforge.pit.adapters.fred.FREDALFREDAdapter._request_with_retry")
    def test_fetch_returns_pit_data(self, mock_req, adapter):
        mock_req.side_effect = _mock_request_with_retry
        q = Query(
            table="macro.fred",
            columns=["value"],
            entities=["GDP"],
            asof="2025-02-15",
        )
        result = adapter.fetch(q)

        from alphaforge.data.types import FetchResult

        assert isinstance(result, FetchResult)
        assert result.source == "fred"
        assert result.is_pit is True
        # Should have 2 obs (the "." missing value is skipped)
        assert len(result.data) == 2

    @patch("alphaforge.pit.adapters.fred.FREDALFREDAdapter._request_with_retry")
    def test_fetch_has_pit_columns(self, mock_req, adapter):
        mock_req.side_effect = _mock_request_with_retry
        q = Query(
            table="macro.fred",
            columns=["value"],
            entities=["GDP"],
            asof="2025-02-15",
        )
        result = adapter.fetch(q)
        assert "series_key" in result.data.columns
        assert "obs_date" in result.data.columns
        assert "asof_utc" in result.data.columns
        assert "value" in result.data.columns

    @patch("alphaforge.pit.adapters.fred.FREDALFREDAdapter._request_with_retry")
    def test_fetch_multiple_series(self, mock_req, adapter):
        mock_req.side_effect = _mock_request_with_retry
        q = Query(
            table="macro.fred",
            columns=["value"],
            entities=["GDP", "GDPC1"],
            asof="2025-02-15",
        )
        result = adapter.fetch(q)
        # Each series returns 2 valid obs → 4 total
        assert len(result.data) == 4
        assert set(result.data["series_key"].unique()) == {"GDP", "GDPC1"}


# ---------------------------------------------------------------------------
# Cache integration
# ---------------------------------------------------------------------------


class TestFREDAdapterCache:
    @patch("alphaforge.pit.adapters.fred.FREDALFREDAdapter._request_with_retry")
    def test_second_fetch_uses_cache(self, mock_req, adapter):
        mock_req.side_effect = _mock_request_with_retry
        q = Query(
            table="macro.fred",
            columns=["value"],
            entities=["GDP"],
            asof="2025-02-15",
        )
        fresh = adapter.fetch(q)
        initial_count = mock_req.call_count

        # Second fetch should use cache
        cached = adapter.fetch(q)
        assert initial_count > 0
        assert mock_req.call_count == initial_count
        assert cached.cached_at is not None
        assert fresh.result_kind == cached.result_kind == "snapshot"
        assert fresh.snapshot_asof == cached.snapshot_asof == pd.Timestamp("2025-02-15", tz="UTC")
        pd.testing.assert_frame_equal(fresh.data, cached.data)

        with duckdb.connect() as conn:
            pit = PITAccessor(conn)
            with pytest.raises(PITContractError, match="release-backed revisions"):
                ingest_fetch_result(pit, cached)
            assert conn.execute("SELECT count(*) FROM pit_observations").fetchone()[0] == 0

    @patch("alphaforge.pit.adapters.fred.FREDALFREDAdapter._request_with_retry")
    def test_max_staleness_zero_bypasses_cache(self, mock_req, adapter):
        mock_req.side_effect = _mock_request_with_retry
        q = Query(
            table="macro.fred",
            columns=["value"],
            entities=["GDP"],
            asof="2025-02-15",
        )
        adapter.fetch(q)
        initial_count = mock_req.call_count

        adapter.fetch(q, max_staleness=timedelta(0))
        assert mock_req.call_count > initial_count


# ---------------------------------------------------------------------------
# list_entities / prefetch
# ---------------------------------------------------------------------------


class TestFREDAdapterMisc:
    def test_list_entities_returns_list(self, adapter):
        from alphaforge.data.contracts import UnsupportedOperationError

        with pytest.raises(UnsupportedOperationError):
            adapter.list_entities("macro.fred")

    def test_default_prefetch(self, adapter):
        from alphaforge.data.contracts import UnsupportedOperationError

        with pytest.raises(UnsupportedOperationError):
            adapter.prefetch("macro.fred")


def test_fred_cache_respects_snapshot_and_observation_coverage(adapter):
    from alphaforge.data.context import DataContext

    calls = []

    def fetch_asof(series_id, asof_date, start=None, end=None):
        calls.append((asof_date, start, end))
        dates = [date(2024, 7, 1), date(2024, 10, 1)]
        return [SimpleNamespace(series_key=series_id, obs_date=d, asof_date=asof_date,
                                value=1.0 if asof_date < date(2025, 3, 1) else 2.0)
                for d in dates if (start is None or start <= d) and (end is None or d <= end)]

    adapter._fred.fetch_asof = fetch_asof
    ctx = DataContext.from_adapters(adapter)
    kwargs = dict(columns=["value"], entities=["GDP"], start="2024-10-01", end="2024-10-01")
    later = ctx.load("macro.fred", asof="2025-03-15", **kwargs)
    earlier = ctx.load("macro.fred", asof="2025-02-15", **kwargs)
    assert later.data.value.tolist() == [2.0]
    assert earlier.data.value.tolist() == [1.0]
    assert earlier.data.asof_utc.max() <= pd.Timestamp("2025-02-15")
    expanded = ctx.load("macro.fred", columns=["value"], entities=["GDP"],
                        asof="2025-02-15", start="2024-07-01", end="2024-10-01")
    assert expanded.data.value.tolist() == [1.0, 1.0]
    pd.testing.assert_frame_equal(earlier.data, ctx.load("macro.fred", asof="2025-02-15", **kwargs).data)
    assert len(calls) == 3


def test_fred_failure_is_strict_unless_partial_is_requested(adapter):
    def provider(series_id, asof_date, start=None, end=None):
        if series_id == "GDPC1":
            raise RuntimeError("provider failed")
        return [SimpleNamespace(series_key=series_id, obs_date=date(2025, 1, 1),
                                asof_date=asof_date, value=2.0)]

    adapter._fred.fetch_asof = provider
    query = Query("macro.fred", ["value"], entities=["GDP", "GDPC1"], asof="2025-02-15")
    with pytest.raises(RuntimeError, match="GDPC1"):
        adapter.fetch(query)

    from alphaforge.data.contracts import FetchPolicy

    result = adapter.fetch(query, policy=FetchPolicy(allow_partial=True))
    assert result.complete is False
    assert result.requested_entities == ("GDP", "GDPC1")
    assert result.data.series_key.tolist() == ["GDP"]
    assert result.failures[0].entity == "GDPC1"
    assert result.failures[0].error_type == "RuntimeError"
    assert result.result_kind == "snapshot"
    assert result.snapshot_asof == pd.Timestamp("2025-02-15", tz="UTC")
    assert result.availability_precision == "date"
    assert result.availability_basis == "snapshot"


@pytest.mark.parametrize("changes", [
    {"columns": ["bogus"]}, {"vintage": "first"},
    {"vintage": "specific", "vintage_id": "missing"}, {"grid": "monthly"},
    {"entities": None}, {"table": "unknown"},
])
def test_fred_rejects_unsupported_queries_before_io(adapter, changes):
    query_args = dict(table="macro.fred", columns=["value"], entities=["GDP"], asof="2025-02-15")
    query_args.update(changes)
    with patch.object(adapter._fred, "fetch_asof") as fetch:
        with pytest.raises((ValueError, KeyError)):
            adapter.fetch(Query(**query_args))
        fetch.assert_not_called()


def test_fred_empty_selection_retains_schema_and_metadata(adapter):
    result = adapter.fetch(Query("macro.fred", [], entities=[], asof="2025-02-15"))
    assert list(result.data) == ["series_key", "obs_date", "asof_utc", "value"]
    assert result.data.empty
    assert result.result_kind == "snapshot"
    assert result.requested_entities == ()


def test_fred_partial_policy_does_not_hide_normalization_or_cache_failures(adapter):
    from alphaforge.data.contracts import FetchPolicy

    adapter._fred.fetch_asof = lambda **kwargs: [object()]
    with pytest.raises(AttributeError):
        adapter.fetch(Query("macro.fred", ["value"], entities=["GDP"]),
                      policy=FetchPolicy(allow_partial=True))


def test_snapshot_manifest_distinguishes_reacquisition_and_survives_cache_reopen(tmp_path, monkeypatch):
    from hashlib import sha256

    from alphaforge.data.cache_layer import CacheLayer
    from alphaforge.data.contracts import FetchPolicy
    from alphaforge.data.sources.fred import FREDSourceAdapter

    path = str(tmp_path / "cache.duckdb")
    query = Query("macro.fred", [], start=pd.Timestamp("2024-01-01"),
                  end=pd.Timestamp("2024-12-31"), asof=pd.Timestamp("2025-02-01"),
                  entities=["GDP", "EMPTY", "FAILED"])
    calls = []
    value = 1.0

    def acquire(_, *, series_id, **kwargs):
        calls.append(series_id)
        if series_id == "FAILED":
            raise RuntimeError("provider-secret")
        if series_id == "EMPTY":
            return []
        return [SimpleNamespace(series_key="GDP", obs_date=date(2024, 10, 1),
                                asof_date=date(2025, 2, 1), value=value, units="USD")]

    monkeypatch.setattr(FREDALFREDAdapter, "fetch_asof", acquire)
    with duckdb.connect(path) as conn:
        fred = FREDSourceAdapter("credential-secret", conn)
        result = fred.fetch(query, policy=FetchPolicy(allow_partial=True))
        first, empty = [item.manifest for item in result.acquisitions]
        assert not result.complete and result.failures[0].entity == "FAILED"
        assert first.result_kind == "snapshot"
        assert first.availability_precision == "date"
        assert first.requested_end == "2024-12-31T00:00:00+00:00"
        assert first.observed_end == "2024-10-01T00:00:00+00:00"
        assert first.units == (("value", "USD"),)
        assert empty.row_count == 0 and empty.observed_start is None
        assert "secret" not in first.to_json()
        payload, = conn.execute("SELECT payload FROM cache_fetches WHERE series_key = 'GDP'").fetchone()
        assert sha256(payload).hexdigest() == first.payload_sha256

    with duckdb.connect(path) as conn:
        fred = FREDSourceAdapter("credential-secret", conn)
        cache = CacheLayer(conn, namespace=fred.cache_namespace)
        assert cache.get_acquisition_manifest(first.acquisition_id) == first
        from dataclasses import replace

        narrower = replace(query, entities=["GDP"], start=pd.Timestamp("2024-09-01"))
        cached = fred.fetch(narrower)
        assert cached.acquisitions[0].manifest == first
        assert calls == ["GDP", "EMPTY", "FAILED"]
        refresh = FetchPolicy(cache_mode="refresh")
        same = fred.fetch(narrower, policy=refresh).acquisitions[0].manifest
        assert same.payload_sha256 == first.payload_sha256
        assert same.acquisition_id != first.acquisition_id
        assert cache.get_acquisition_manifest(first.acquisition_id) is None
        value = 2.0
        changed = fred.fetch(narrower, policy=refresh).acquisitions[0].manifest
        assert changed.acquisition_id != same.acquisition_id
        assert changed.payload_sha256 != same.payload_sha256
        assert changed.requested_asof == same.requested_asof

        sql = "SELECT payload FROM cache_fetches WHERE acquisition_id = ?"
        changed_payload, = conn.execute(sql, [changed.acquisition_id]).fetchone()
        conn.execute(
            "UPDATE cache_fetches SET payload = ? WHERE acquisition_id = ?",
            [b"mismatched bytes", changed.acquisition_id],
        )
        assert cache.get_acquisition_manifest(changed.acquisition_id) is None
        assert cache.lookup_fetch(
            query=narrower, source="fred", is_pit=True, series_key="GDP", variant="snapshot:2025-02-01",
        ) is None
        conn.execute("UPDATE cache_fetches SET payload = ? WHERE acquisition_id = ?",
                     [changed_payload, changed.acquisition_id])
        conn.execute("UPDATE cache_fetches SET acquisition_id = NULL, acquisition_manifest = NULL")
        legacy = fred.fetch(narrower)
        assert legacy.acquisitions[0].manifest is None
        assert legacy.data.value.tolist() == [2.0]
