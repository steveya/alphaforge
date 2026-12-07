"""Phase 4 – TiingoAdapter: SourceAdapterBase for Tiingo EOD market data.

TDD: tests written BEFORE implementation.
Uses mocked HTTP to avoid real API calls.
"""

from __future__ import annotations

from datetime import timedelta
from unittest.mock import patch

import duckdb
import pandas as pd
import pytest

from alphaforge.data.adapter import SourceAdapter
from alphaforge.data.query import Query

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TIINGO_RESPONSE = [
    {
        "date": "2025-01-02T00:00:00+00:00",
        "close": 480.0,
        "adjClose": 480.0,
        "high": 482.0,
        "adjHigh": 482.0,
        "low": 478.0,
        "adjLow": 478.0,
        "open": 479.0,
        "adjOpen": 479.0,
        "volume": 1000000,
        "adjVolume": 1000000,
    },
    {
        "date": "2025-01-03T00:00:00+00:00",
        "close": 482.5,
        "adjClose": 482.5,
        "high": 484.0,
        "adjHigh": 484.0,
        "low": 480.0,
        "adjLow": 480.0,
        "open": 481.0,
        "adjOpen": 481.0,
        "volume": 1100000,
        "adjVolume": 1100000,
    },
]


class MockResponse:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception(f"HTTP {self.status_code}")

    def json(self):
        return self._data


@pytest.fixture
def adapter(tmp_path):
    from alphaforge.data.sources.tiingo import TiingoAdapter

    conn = duckdb.connect(str(tmp_path / "cache.duckdb"))
    return TiingoAdapter(api_key="test_key", cache_conn=conn)


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


class TestTiingoAdapterProtocol:
    def test_is_source_adapter(self, adapter):
        assert isinstance(adapter, SourceAdapter)

    def test_source_name(self, adapter):
        assert adapter.source_name == "tiingo"

    def test_datasets(self, adapter):
        assert "market.ohlcv" in adapter.datasets


# ---------------------------------------------------------------------------
# Fetch with mocked HTTP
# ---------------------------------------------------------------------------


class TestTiingoAdapterFetch:
    @patch("alphaforge.data.sources.tiingo.requests.get")
    def test_fetch_returns_fetch_result(self, mock_get, adapter):
        mock_get.return_value = MockResponse(TIINGO_RESPONSE)
        q = Query(
            table="market.ohlcv",
            columns=["close", "volume"],
            entities=["SPY"],
            start="2025-01-02",
            end="2025-01-03",
        )
        result = adapter.fetch(q)

        from alphaforge.data.types import FetchResult

        assert isinstance(result, FetchResult)
        assert result.source == "tiingo"
        assert result.dataset == "market.ohlcv"
        assert result.is_pit is False
        assert len(result.data) == 2

    @patch("alphaforge.data.sources.tiingo.requests.get")
    def test_fetch_includes_correct_columns(self, mock_get, adapter):
        mock_get.return_value = MockResponse(TIINGO_RESPONSE)
        q = Query(
            table="market.ohlcv",
            columns=["close", "volume"],
            entities=["SPY"],
            start="2025-01-02",
            end="2025-01-03",
        )
        result = adapter.fetch(q)
        assert "close" in result.data.columns
        assert "volume" in result.data.columns
        assert "series_key" in result.data.columns
        assert "obs_date" in result.data.columns

    @patch("alphaforge.data.sources.tiingo.requests.get")
    def test_fetch_multiple_tickers(self, mock_get, adapter):
        mock_get.return_value = MockResponse(TIINGO_RESPONSE)
        q = Query(
            table="market.ohlcv",
            columns=["close"],
            entities=["SPY", "AAPL"],
            start="2025-01-02",
            end="2025-01-03",
        )
        result = adapter.fetch(q)
        # Two tickers, each returning 2 rows
        assert len(result.data) == 4
        assert mock_get.call_count == 2


# ---------------------------------------------------------------------------
# Cache integration
# ---------------------------------------------------------------------------


class TestTiingoAdapterCache:
    @patch("alphaforge.data.sources.tiingo.requests.get")
    def test_second_fetch_uses_cache(self, mock_get, adapter):
        mock_get.return_value = MockResponse(TIINGO_RESPONSE)
        q = Query(
            table="market.ohlcv",
            columns=["close"],
            entities=["SPY"],
            start="2025-01-02",
            end="2025-01-03",
        )
        # First fetch hits API
        adapter.fetch(q)
        assert mock_get.call_count == 1

        # Second fetch should use cache — no additional API call
        result2 = adapter.fetch(q)
        assert mock_get.call_count == 1
        assert result2.cached_at is not None
        assert len(result2.data) == 2

    @patch("alphaforge.data.sources.tiingo.requests.get")
    def test_max_staleness_zero_bypasses_cache(self, mock_get, adapter):
        mock_get.return_value = MockResponse(TIINGO_RESPONSE)
        q = Query(
            table="market.ohlcv",
            columns=["close"],
            entities=["SPY"],
            start="2025-01-02",
            end="2025-01-03",
        )
        adapter.fetch(q)
        assert mock_get.call_count == 1

        # Force fresh fetch
        adapter.fetch(q, max_staleness=timedelta(0))
        assert mock_get.call_count == 2


# ---------------------------------------------------------------------------
# list_entities
# ---------------------------------------------------------------------------


class TestTiingoAdapterListEntities:
    def test_list_entities_not_supported(self, adapter):
        from alphaforge.data.contracts import UnsupportedOperationError

        with pytest.raises(UnsupportedOperationError):
            adapter.list_entities("market.ohlcv")


@patch("alphaforge.data.sources.tiingo.requests.get")
def test_cache_preserves_ohlcv_and_allows_new_projection(mock_get, adapter):
    mock_get.return_value = MockResponse(TIINGO_RESPONSE)
    q = Query("market.ohlcv", ["close"], entities=["SPY"], start="2025-01-02", end="2025-01-03")
    first = adapter.fetch(q)
    pd.testing.assert_frame_equal(first.data, adapter.fetch(q).data)
    all_fields = Query("market.ohlcv", ["open", "high", "low", "close", "volume"],
                       entities=["SPY"], start=q.start, end=q.end)
    cached = adapter.fetch(all_fields)
    assert mock_get.call_count == 1
    assert cached.data.iloc[0].to_dict() == {
        "series_key": "SPY", "obs_date": pd.Timestamp("2025-01-02"),
        "open": 479.0, "high": 482.0, "low": 478.0, "close": 480.0, "volume": 1000000,
    }


@pytest.mark.parametrize("payload", [{}, [{"date": "2025-01-02"}], [dict(TIINGO_RESPONSE[0], date="NaT")]])
@patch("alphaforge.data.sources.tiingo.requests.get")
def test_tiingo_malformed_success_response_is_not_cached(mock_get, adapter, payload):
    from alphaforge.data.contracts import DataFetchError

    query = Query("market.ohlcv", ["close"], entities=["SPY"])
    mock_get.return_value = MockResponse(payload)
    with pytest.raises(DataFetchError):
        adapter.fetch(query)
    mock_get.return_value = MockResponse(TIINGO_RESPONSE)
    recovered = adapter.fetch(query)
    assert recovered.cached_at is None
    assert len(recovered.data) == 2


@patch("alphaforge.data.sources.tiingo.requests.get")
def test_cache_refetches_disjoint_and_expanding_ranges(mock_get, adapter):
    def respond(url, params, **kwargs):
        rows = [r for r in TIINGO_RESPONSE
                if params["startDate"] <= r["date"][:10] <= params["endDate"]]
        return MockResponse(rows)

    mock_get.side_effect = respond
    for start, end, expected in [("2025-01-02", "2025-01-02", 1),
                                 ("2025-01-03", "2025-01-03", 1),
                                 ("2025-01-02", "2025-01-03", 2)]:
        result = adapter.fetch(Query("market.ohlcv", ["close"], entities=["SPY"], start=start, end=end))
        assert len(result.data) == expected
        assert result.cached_at is None
    assert mock_get.call_count == 3
    subset = adapter.fetch(Query("market.ohlcv", ["close"], entities=["SPY"], start="2025-01-03", end="2025-01-03"))
    assert subset.data.close.tolist() == [482.5]
    assert subset.cached_at is not None
    assert mock_get.call_count == 3


@patch("alphaforge.data.sources.tiingo.requests.get")
def test_refresh_invalidates_older_broader_acquisition(mock_get, adapter):
    rows = [dict(r) for r in TIINGO_RESPONSE]

    def respond(url, params, **kwargs):
        return MockResponse([r for r in rows
                             if params["startDate"] <= r["date"][:10] <= params["endDate"]])

    mock_get.side_effect = respond
    broad = Query("market.ohlcv", ["close"], entities=["SPY"], start="2025-01-02", end="2025-01-03")
    narrow = Query("market.ohlcv", ["close"], entities=["SPY"], start="2025-01-03", end="2025-01-03")
    adapter.fetch(broad)
    rows[1]["adjClose"] = 490.0
    adapter.fetch(narrow, max_staleness=timedelta(0))
    assert adapter.fetch(narrow).data.close.tolist() == [490.0]
    result = adapter.fetch(broad)
    assert result.data.close.tolist() == [480.0, 490.0]
    assert mock_get.call_count == 3
    assert len(adapter.fetch(broad).data) == 2


@patch("alphaforge.data.sources.tiingo.requests.get")
def test_adjusted_and_raw_cache_entries_are_isolated(mock_get):
    from alphaforge.data.sources.tiingo import TiingoAdapter

    response = [dict(TIINGO_RESPONSE[0], adjClose=240.0)]
    mock_get.return_value = MockResponse(response)
    conn = duckdb.connect()
    adjusted = TiingoAdapter("key", cache_conn=conn)
    raw = TiingoAdapter("key", cache_conn=conn, use_adjusted=False)
    query = Query("market.ohlcv", ["close"], entities=["SPY"])
    assert adjusted.fetch(query).data.close.tolist() == [240.0]
    assert raw.fetch(query).data.close.tolist() == [480.0]
    assert adjusted.fetch(query).data.close.tolist() == [240.0]
    assert mock_get.call_count == 2


@patch("alphaforge.data.sources.tiingo.requests.get")
def test_legacy_rows_without_coverage_refetch(mock_get, adapter):
    mock_get.return_value = MockResponse(TIINGO_RESPONSE)
    adapter._cache.store(pd.DataFrame({
        "series_key": ["SPY"], "obs_date": pd.to_datetime(["2025-01-02"]), "value": [123.0],
    }), dataset="market.ohlcv", source="tiingo", is_pit=False)
    result = adapter.fetch(Query("market.ohlcv", ["close"], entities=["SPY"]))
    assert result.data.close.tolist() == [480.0, 482.5]
    assert result.cached_at is None
    assert mock_get.call_count == 1


@patch("alphaforge.data.sources.tiingo.requests.get")
def test_omitted_bounds_do_not_claim_all_history(mock_get, adapter):
    mock_get.return_value = MockResponse(TIINGO_RESPONSE)
    implicit = Query("market.ohlcv", ["close"], entities=["SPY"])
    adapter.fetch(implicit)
    bounded = Query("market.ohlcv", ["close"], entities=["SPY"], start="2025-01-02", end="2025-01-03")
    assert adapter.fetch(bounded).cached_at is None
    assert mock_get.call_count == 2
    assert adapter.fetch(implicit).cached_at is None
    assert mock_get.call_count == 3


@patch("alphaforge.data.sources.tiingo.requests.get")
def test_empty_success_is_cached_and_refresh_can_remove_previous_rows(mock_get, adapter):
    mock_get.return_value = MockResponse(TIINGO_RESPONSE)
    query = Query("market.ohlcv", ["close", "volume"], entities=["SPY"], start="2025-01-02", end="2025-01-03")
    assert not adapter.fetch(query).data.empty
    mock_get.return_value = MockResponse([])
    empty = adapter.fetch(query, max_staleness=timedelta(0))
    cached = adapter.fetch(query)
    assert empty.data.empty
    assert list(empty.data) == ["series_key", "obs_date", "close", "volume"]
    pd.testing.assert_frame_equal(empty.data, cached.data)
    assert cached.cached_at is not None
    assert mock_get.call_count == 2


@pytest.mark.parametrize("changes", [
    {"columns": ["bogus"]}, {"asof": "2025-01-01"}, {"vintage": "first"},
    {"vintage_id": "missing"}, {"grid": "monthly"}, {"entities": None},
    {"table": "unknown"},
])
@patch("alphaforge.data.sources.tiingo.requests.get")
def test_tiingo_rejects_unsupported_queries_before_io(mock_get, adapter, changes):
    mock_get.return_value = MockResponse(TIINGO_RESPONSE)
    query_args = dict(table="market.ohlcv", columns=["close"], entities=["SPY"])
    query_args.update(changes)
    with pytest.raises((ValueError, KeyError)):
        adapter.fetch(Query(**query_args))
    mock_get.assert_not_called()


@patch("alphaforge.data.sources.tiingo.requests.get")
def test_tiingo_all_columns_and_empty_entities_are_explicit(mock_get, adapter):
    mock_get.return_value = MockResponse(TIINGO_RESPONSE)
    all_columns = adapter.fetch(Query("market.ohlcv", [], entities=["SPY"]))
    assert list(all_columns.data) == ["series_key", "obs_date", "open", "high", "low", "close", "volume"]
    empty = adapter.fetch(Query("market.ohlcv", [], entities=[]))
    assert empty.data.empty
    assert list(empty.data) == list(all_columns.data)
    assert empty.result_kind == "observations"
    assert mock_get.call_count == 1


@patch("alphaforge.data.sources.tiingo.requests.get")
def test_tiingo_mixed_fetch_retains_per_entity_provenance(mock_get, adapter):
    mock_get.return_value = MockResponse(TIINGO_RESPONSE)
    adapter.fetch(Query("market.ohlcv", ["close"], entities=["SPY"]))
    result = adapter.fetch(Query("market.ohlcv", ["close"], entities=["SPY", "AAPL"]))
    assert [item.entity for item in result.acquisitions] == ["SPY", "AAPL"]
    assert result.acquisitions[0].cached_at is not None
    assert result.acquisitions[1].cached_at is None
    assert result.cached_at == result.acquisitions[0].cached_at
    assert result.requested_entities == ("SPY", "AAPL")


@patch("alphaforge.data.sources.tiingo.requests.get")
def test_tiingo_partial_policy_reports_provider_failure(mock_get, adapter):
    import requests

    from alphaforge.data.contracts import FetchPolicy

    def provider(url, **kwargs):
        if "/AAPL/" in url:
            raise requests.HTTPError("token=secret")
        return MockResponse(TIINGO_RESPONSE)

    mock_get.side_effect = provider
    query = Query("market.ohlcv", ["close"], entities=["SPY", "AAPL"])
    with pytest.raises(RuntimeError, match="AAPL") as caught:
        adapter.fetch(query)
    assert "secret" not in str(caught.value)
    result = adapter.fetch(query, policy=FetchPolicy(allow_partial=True))
    assert result.complete is False
    assert result.failures[0].entity == "AAPL"
    assert "secret" not in result.failures[0].message


@patch("alphaforge.data.sources.tiingo.requests.get")
def test_tiingo_new_cache_policy_controls_refresh_and_stale_reuse(mock_get, adapter):
    from alphaforge.data.contracts import FetchPolicy
    from alphaforge.data.types import StaleDataWarning

    mock_get.return_value = MockResponse(TIINGO_RESPONSE)
    query = Query("market.ohlcv", ["close"], entities=["SPY"])
    adapter.fetch(query)
    with pytest.warns(StaleDataWarning):
        stale = adapter.fetch(query, policy=FetchPolicy(cache_mode="allow_stale", max_age=timedelta(0)))
    assert stale.cached_at is not None
    assert mock_get.call_count == 1
    fresh = adapter.fetch(query, policy=FetchPolicy(max_age=timedelta(0)))
    assert fresh.cached_at is None
    assert mock_get.call_count == 2
    adapter.fetch(query, policy=FetchPolicy(cache_mode="refresh"))
    assert mock_get.call_count == 3
    with pytest.raises(ValueError, match="combine"):
        adapter.fetch(query, policy=FetchPolicy(), max_staleness=timedelta(days=1))
    assert mock_get.call_count == 3
