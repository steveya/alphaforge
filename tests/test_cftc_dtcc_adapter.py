"""Phase 6 – CFTCAdapter & DTCCAdapter: bulk SourceAdapters for positioning data.

TDD: tests written BEFORE implementation.
Uses synthetic data to test transform logic and cache integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from io import BytesIO
from zipfile import ZipFile

import duckdb
import pandas as pd
import pytest

from alphaforge.data.adapter import SourceAdapter
from alphaforge.data.query import Query

# ---------------------------------------------------------------------------
# Synthetic raw data (mimics what CFTCCoTSource/DTCCPPDSource.fetch returns)
# ---------------------------------------------------------------------------


def _raw_cot_df():
    """Mimics CFTCCoTSource.fetch() output: wide format per entity/date."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-10", "2025-01-10", "2025-01-17", "2025-01-17"]),
            "entity_id": ["futures.eur.lev_money.cftc", "futures.gbp.lev_money.cftc",
                          "futures.eur.lev_money.cftc", "futures.gbp.lev_money.cftc"],
            "long_positions": [1000.0, 2000.0, 1100.0, 2100.0],
            "short_positions": [800.0, 1800.0, 900.0, 1900.0],
            "open_interest": [5000.0, 8000.0, 5200.0, 8200.0],
        }
    )


def _raw_disagg_cot_df():
    """Mimics CFTCDisaggregatedCoTSource.fetch() output."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-10", "2025-01-10", "2025-01-17", "2025-01-17"]),
            "entity_id": [
                "futures.wheat_srw.m_money.cftc",
                "futures.gold.swap.cftc",
                "futures.wheat_srw.m_money.cftc",
                "futures.gold.swap.cftc",
            ],
            "long_positions": [3000.0, 5000.0, 3200.0, 5100.0],
            "short_positions": [2800.0, 4200.0, 2900.0, 4300.0],
            "open_interest": [15000.0, 25000.0, 15500.0, 25200.0],
        }
    )


def _raw_dtcc_df():
    """Mimics DTCCPPDSource.fetch() output."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-02", "2025-01-02", "2025-01-03", "2025-01-03"]),
            "entity_id": ["dtccppd.fx.eur", "dtccppd.fx.gbp",
                          "dtccppd.fx.eur", "dtccppd.fx.gbp"],
            "asof_utc": pd.to_datetime(["2025-01-02", "2025-01-02", "2025-01-03", "2025-01-03"]),
            "trade_count": [100, 200, 110, 210],
            "notional_sum": [1e9, 2e9, 1.1e9, 2.1e9],
            "price_mean": [1.05, 1.26, 1.06, 1.27],
            "dv01_proxy_sum": [50000.0, 60000.0, 52000.0, 62000.0],
            "notional_median": [5e6, 6e6, 5.5e6, 6.5e6],
        }
    )


def _raw_dtcc_family_df():
    """Daily DTCC output with distinct FX and IRS family entity ids."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2025-01-02",
                    "2025-01-02",
                    "2025-01-02",
                    "2025-01-02",
                    "2025-01-03",
                    "2025-01-03",
                ]
            ),
            "entity_id": [
                "dtccppd.fx.fx_forward.usd.1m",
                "dtccppd.fx.fx_swap.eur.3m",
                "dtccppd.rates.interest_rate_swap.usd.5y",
                "dtccppd.rates.cross_currency_swap.usd.5y",
                "dtccppd.fx.fx_swap.gbp.6m",
                "dtccppd.rates.interest_rate_swap.eur.10y",
            ],
            "asof_utc": pd.to_datetime(
                [
                    "2025-01-02T15:00:00Z",
                    "2025-01-02T15:00:00Z",
                    "2025-01-02T15:00:00Z",
                    "2025-01-02T15:00:00Z",
                    "2025-01-03T15:00:00Z",
                    "2025-01-03T15:00:00Z",
                ]
            ),
            "trade_count": [100, 90, 60, 40, 120, 55],
            "notional_sum": [10e6, 15e6, 50e6, 35e6, 12e6, 42e6],
            "price_mean": [1.085, 0.0025, 0.032, 0.015, 0.0040, 0.028],
            "price_std": [0.01, 0.002, 0.001, 0.0015, 0.0025, 0.0012],
            "notional_median": [5e6, 7.5e6, 25e6, 17.5e6, 6e6, 21e6],
            "trade_count_large": [4, 5, 3, 2, 6, 3],
            "dv01_proxy_sum": [0.0, 0.0, 120_000.0, 80_000.0, 0.0, 140_000.0],
        }
    )


@dataclass
class _StubDTCCSource:
    table_frames: dict[str, pd.DataFrame]
    queries: list[Query]

    def __init__(self, table_frames: dict[str, pd.DataFrame]) -> None:
        self.table_frames = table_frames
        self.queries = []

    def schemas(self):
        return {}

    def fetch(self, q: Query) -> pd.DataFrame:
        self.queries.append(q)
        return self.table_frames[q.table].copy()


@pytest.mark.parametrize("family", ["cot", "dtcc"])
def test_bulk_adapter_applies_cutoff_on_fresh_and_cached_loads(family):
    from alphaforge.data.context import DataContext
    from alphaforge.data.sources.cftc import CFTCAdapter
    from alphaforge.data.sources.dtcc import DTCCFXAdapter

    if family == "cot":
        adapter = CFTCAdapter(raw_fetcher=lambda start, end: _raw_cot_df(), cache_namespace="test-fixture", cache_conn=duckdb.connect())
        dataset = "cot.tff"
        entity = "cftc.cot.tff.futures.eur.lev_money.cftc.net_positions"
        cutoff, expected = "2025-01-11", 1
    else:
        adapter = DTCCFXAdapter(source=_StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_family_df()}),
                                cache_namespace="test-fixture", cache_conn=duckdb.connect())
        dataset = "dtcc.fx"
        entity = "dtcc.fx.dtccppd.fx.fx_forward.usd.1m.trade_count"
        cutoff, expected = "2025-01-02T14:00Z", 0
    ctx = DataContext.from_adapters(adapter)
    first = ctx.load(dataset, columns=["value", "source"], entities=[entity], asof=cutoff)
    assert len(first.data) == expected
    assert (pd.to_datetime(first.data.asof_utc, utc=True) <= pd.Timestamp(cutoff, tz="UTC")).all()
    cached = ctx.load(dataset, columns=["value", "source"], entities=[entity], asof=cutoff)
    assert cached.cached_at is not None
    pd.testing.assert_frame_equal(first.data, cached.data)
    later = ctx.load(dataset, columns=["value"], entities=[entity], asof="2025-02-01")
    assert len(later.data) > expected
    assert later.cached_at is not None
    assert list(later.data) == ["series_key", "obs_date", "asof_utc", "value"]


def test_builtin_dtcc_cache_isolates_daily_aggregates_by_cutoff():
    from alphaforge.data.context import DataContext
    from alphaforge.data.sources.dtcc import DTCCAdapter

    artifacts = {}
    listing = []
    for day in (2, 5):
        name = f"report_2025_01_{day:02}.zip"
        available = f"2025-01-{day:02}T15:00Z"
        listing.append({"fileName": name, "dissemDTM": available})
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr("daily.csv", "execution_timestamp,reported_at,asset_class,product,currency,tenor,trade_id\n"
                             f"2025-01-02T13:00Z,{available},rates,swap,usd,5y,{day}\n")
        artifacts[name] = buffer.getvalue()

    adapter = DTCCAdapter(
        cache_conn=duckdb.connect(), cache_namespace="test-archives", asset_codes=("IR",),
        list_provider=lambda *_: listing, artifact_provider=artifacts.__getitem__,
        now_fn=lambda: pd.Timestamp("2025-01-06T00:00Z"),
    )
    ctx = DataContext.from_adapters(adapter)
    key = "dtcc.ppd.daily.dtccppd.rates.swap.usd.5y.trade_count"
    common = dict(columns=["value"], entities=[key], start="2025-01-02", end="2025-01-02")

    latest = ctx.load("dtcc.ppd", **common)
    early = ctx.load("dtcc.ppd", asof="2025-01-04", **common)
    cached = ctx.load("dtcc.ppd", asof="2025-01-04", **common)

    assert latest.data["value"].tolist() == [2]
    assert early.data["value"].tolist() == [1]
    assert early.acquisitions[0].cache_variant != latest.acquisitions[0].cache_variant
    assert cached.cached_at is not None
    pd.testing.assert_frame_equal(cached.data, early.data)
    manifest = early.acquisitions[0].manifest
    assert cached.acquisitions[0].manifest == manifest
    assert manifest.result_kind == "revisions"
    assert manifest.availability_basis == "release"
    assert manifest.availability_precision == "timestamp"
    assert manifest.requested_asof == "2025-01-04T00:00:00+00:00"
    assert manifest.requested_entities is None
    assert key in manifest.observed_entities and manifest.row_count > len(early.data)
    assert latest.acquisitions[0].manifest.payload_sha256 != manifest.payload_sha256

    later_week = ctx.load("dtcc.ppd", columns=["value"], entities=[key], end="2025-01-05")
    earlier_week = ctx.load("dtcc.ppd", columns=["value"], entities=[key], end="2025-01-02")
    assert later_week.acquisitions[0].cache_variant != earlier_week.acquisitions[0].cache_variant
    assert earlier_week.cached_at is None
    assert earlier_week.data["value"].tolist() == [2]


def test_builtin_dtcc_prefetch_uses_one_window_clock_across_midnight():
    from alphaforge import DataContext
    from alphaforge.data.sources.dtcc import DTCCAdapter

    listing = []
    artifacts = {}
    for day in (2, 3):
        name = f"report_2025_01_{day:02}.zip"
        timestamp = f"2025-01-{day:02}T00:00Z"
        listing.append({"fileName": name, "dissemDTM": timestamp})
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr("daily.csv", "execution_timestamp,currency,trade_id\n"
                             f"{timestamp},USD,{day}\n")
        artifacts[name] = buffer.getvalue()

    after_midnight = pd.Timestamp("2025-01-03T00:01Z")
    clock = iter([pd.Timestamp("2025-01-02T23:59Z")])
    with duckdb.connect() as conn:
        adapter = DTCCAdapter(
            cache_conn=conn, cache_namespace="midnight", asset_codes=("IR",),
            list_provider=lambda *_: listing, artifact_provider=artifacts.__getitem__,
            now_fn=lambda: next(clock, after_midnight),
        )
        ctx = DataContext.from_adapters(adapter)
        ctx.prefetch("dtcc.ppd")
        refreshed = ctx.load("dtcc.ppd", columns=["value"])
        assert refreshed.cached_at is None
        assert refreshed.data["obs_date"].nunique() == 2
        assert ctx.load("dtcc.ppd", columns=["value"]).cached_at is not None


@pytest.mark.parametrize("report_time", ["", "2025-01-02"])
@pytest.mark.parametrize("inherited_fetch", [False, True])
def test_builtin_dtcc_does_not_promote_retrieval_or_date_labels_to_release_time(
    report_time, inherited_fetch,
):
    from alphaforge import DataContext
    from alphaforge.data.contracts import DataFetchError
    from alphaforge.data.public_web.dtcc_ppd import DTCCPPDSource
    from alphaforge.data.sources.dtcc import DTCCAdapter

    class ConfiguredDTCCSource(DTCCPPDSource):
        pass

    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(
            "daily.csv",
            "execution_timestamp,reported_at,asset_class,product,currency,tenor,trade_id\n"
            f"2025-01-02T13:00Z,{report_time},rates,swap,usd,5y,1\n",
        )
    source_type = ConfiguredDTCCSource if inherited_fetch else DTCCPPDSource
    source = source_type(
        asset_codes=("IR",),
        list_provider=lambda *_: [{"fileName": "report_2025_01_02.zip"}],
        artifact_provider=lambda _: buffer.getvalue(),
        now_fn=lambda: pd.Timestamp("2025-01-06T00:00Z"),
    )
    adapter = DTCCAdapter(source=source)
    ctx = DataContext.from_adapters(adapter)
    with pytest.raises(DataFetchError) as err:
        ctx.load("dtcc.ppd", columns=["value"], start="2025-01-02", end="2025-01-02")
    assert "release timestamp" in str(err.value.__cause__)


def test_dtcc_cache_preserves_lineage_timezone_and_timeseries():
    from alphaforge.data.context import DataContext
    from alphaforge.data.sources.dtcc import DTCCFXAdapter

    source = _StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_family_df()})
    adapter = DTCCFXAdapter(source=source, cache_namespace="test-fixture", cache_conn=duckdb.connect())
    ctx = DataContext.from_adapters(adapter)
    kwargs = dict(columns=["value", "source"], entities=["dtcc.fx.dtccppd.fx.fx_forward.usd.1m.trade_count"])
    fresh = ctx.load("dtcc.fx", **kwargs)
    cached = ctx.load("dtcc.fx", **kwargs)
    pd.testing.assert_frame_equal(fresh.data, cached.data)
    assert cached.data.source.tolist() == ["dtcc_ppd_fx"]
    pd.testing.assert_series_equal(fresh.as_timeseries(date(2025, 1, 3)),
                                   cached.as_timeseries(date(2025, 1, 3)))


@pytest.mark.parametrize("family", ["cot", "dtcc"])
def test_bulk_range_coverage_prefetch_and_refresh(family):
    from alphaforge.data.sources.cftc import CFTCAdapter
    from alphaforge.data.sources.dtcc import DTCCAdapter

    raw = _raw_cot_df() if family == "cot" else _raw_dtcc_df()
    calls = []

    def load(start, end):
        calls.append((start, end))
        dates = pd.to_datetime(raw.date, utc=True)
        mask = pd.Series(True, index=raw.index)
        if start is not None:
            mask &= dates >= pd.Timestamp(start).tz_convert("UTC")
        if end is not None:
            mask &= dates <= pd.Timestamp(end).tz_convert("UTC")
        return raw.loc[mask].copy()

    if family == "cot":
        adapter = CFTCAdapter(raw_fetcher=load, cache_namespace="test-fixture", cache_conn=duckdb.connect())
        dataset = "cot.tff"
        entity = "cftc.cot.tff.futures.eur.lev_money.cftc.long_positions"
        first_day, second_day, publication_start, publication_end = "2025-01-07", "2025-01-14", "2025-01-10", "2025-01-17"
    else:
        class Source(_StubDTCCSource):
            def fetch(self, q):
                return load(q.start, q.end)
        adapter = DTCCAdapter(source=Source({}), cache_namespace="test-fixture", cache_conn=duckdb.connect())
        dataset = "dtcc.ppd"
        entity = "dtcc.ppd.daily.dtccppd.fx.eur.trade_count"
        first_day, second_day, publication_start, publication_end = "2025-01-02", "2025-01-03", "2025-01-02", "2025-01-03"
    first_query = Query(dataset, ["value"], entities=[entity], start=first_day, end=first_day)
    second_query = Query(dataset, ["value"], entities=[entity], start=second_day, end=second_day)
    broad = Query(dataset, ["value"], entities=[entity], start=first_day, end=second_day)
    assert len(adapter.fetch(first_query).data) == 1
    assert len(adapter.fetch(second_query).data) == 1
    assert len(calls) == 2
    assert len(adapter.fetch(broad).data) == 2
    assert len(calls) == 3
    assert len(adapter.fetch(first_query).data) == 1
    assert len(calls) == 3
    adapter.prefetch(dataset, asof_range=(date.fromisoformat(publication_start), date.fromisoformat(publication_end)))
    before = len(calls)
    assert len(adapter.fetch(broad).data) == 2
    assert len(calls) == before
    adapter.fetch(first_query, max_staleness=timedelta(0))
    assert len(adapter.fetch(first_query).data) == 1
    assert len(adapter.fetch(broad).data) == 2
    assert len(calls) == before + 2


@pytest.mark.parametrize("family", ["cot", "dtcc"])
def test_injected_bulk_sources_without_namespace_use_instance_local_cache(family):
    from alphaforge.data.sources.cftc import CFTCAdapter
    from alphaforge.data.sources.dtcc import DTCCAdapter

    with duckdb.connect() as conn:
        if family == "cot":
            left = CFTCAdapter(raw_fetcher=lambda *_: _raw_cot_df(), cache_conn=conn)
            right = CFTCAdapter(
                raw_fetcher=lambda *_: _raw_cot_df().assign(long_positions=999), cache_conn=conn,
            )
            query = Query("cot.tff", ["value"], entities=["cftc.cot.tff.futures.eur.lev_money.cftc.long_positions"])
        else:
            first = _StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_df()})
            second = _StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_df().assign(trade_count=999)})
            left = DTCCAdapter(source=first, cache_conn=conn)
            right = DTCCAdapter(source=second, cache_conn=conn)
            query = Query("dtcc.ppd", ["value"], entities=["dtcc.ppd.daily.dtccppd.fx.eur.trade_count"])
        first = left.fetch(query)
        second = right.fetch(query)
        assert len(first.data) and len(second.data)
        assert first.data["value"].tolist() != second.data["value"].tolist()
        assert left.fetch(query).cached_at is not None
        assert left.cache_namespace != right.cache_namespace


def test_configured_dtcc_sources_do_not_share_cached_values():
    from alphaforge.data.sources.dtcc import DTCCAdapter

    conn = duckdb.connect()
    first = _StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_df()})
    second = _StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_df().assign(trade_count=999)})
    left = DTCCAdapter(source=first, cache_conn=conn, cache_namespace="configured-left")
    right = DTCCAdapter(source=second, cache_conn=conn, cache_namespace="configured-right")
    query = Query("dtcc.ppd", ["value"], entities=["dtcc.ppd.daily.dtccppd.fx.eur.trade_count"])
    assert left.fetch(query).data.value.tolist() == [100, 110]
    assert right.fetch(query).data.value.tolist() == [999, 999]
    assert len(second.queries) == 1
    assert left.fetch(query).data.value.tolist() == [100, 110]


def test_builtin_dtcc_cache_namespace_tracks_normalized_provider_configuration(monkeypatch):
    import alphaforge.data.sources.dtcc as module

    sources = []

    def factory(**kwargs):
        raw = _raw_dtcc_df()
        if kwargs.get("jurisdiction", "CFTC").upper() == "SEC":
            raw = raw.assign(trade_count=999)
        source = _StubDTCCSource({"dtcc.ppd.daily": raw})
        sources.append(source)
        return source

    monkeypatch.setattr(module, "DTCCPPDSource", factory)
    conn = duckdb.connect()
    left = module.DTCCAdapter(cache_conn=conn)
    same = module.DTCCAdapter(cache_conn=conn, jurisdiction="cftc",
                              api_base_url="https://pddata.dtcc.com/ppd/api/")
    other = module.DTCCAdapter(cache_conn=conn, jurisdiction="SEC")
    assert left.cache_namespace == same.cache_namespace
    assert left.cache_namespace != other.cache_namespace
    query = Query("dtcc.ppd", ["value"], entities=["dtcc.ppd.daily.dtccppd.fx.eur.trade_count"])
    assert left.fetch(query).data.value.tolist() == [100, 110]
    cached = same.fetch(query)
    assert cached.cached_at is not None
    assert not sources[1].queries
    assert cached.acquisitions[0].cache_namespace == left.cache_namespace
    assert other.fetch(query).data.value.tolist() == [999, 999]


@pytest.mark.parametrize("keyword", ["http_client", "list_provider", "artifact_provider", "now_fn"])
def test_dtcc_custom_provider_uses_instance_local_cache(monkeypatch, keyword):
    import alphaforge.data.sources.dtcc as module

    def factory(**kwargs):
        assert keyword in kwargs
        return _StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_df()})

    monkeypatch.setattr(module, "DTCCPPDSource", factory)
    with duckdb.connect() as conn:
        first = module.DTCCAdapter(cache_conn=conn, **{keyword: object()})
        second = module.DTCCAdapter(cache_conn=conn, **{keyword: object()})
    assert first.cache_namespace != second.cache_namespace


@pytest.mark.parametrize("fixture,table", [("cftc_adapter", "cot.tff"), ("dtcc_adapter", "dtcc.ppd")])
def test_bulk_failure_policy_is_explicit_and_does_not_cache_failure(request, fixture, table):
    from alphaforge.data.contracts import DataFetchError, FetchPolicy

    adapter = request.getfixturevalue(fixture)
    original = adapter._raw_fetch

    def failed(*args):
        raise RuntimeError("token=secret")

    adapter._raw_fetch = failed
    query = Query(table, [])
    with pytest.raises(DataFetchError) as caught:
        adapter.fetch(query)
    assert "secret" not in str(caught.value)
    partial = adapter.fetch(query, policy=FetchPolicy(allow_partial=True))
    assert not partial.complete
    assert partial.failures[0].error_type == "RuntimeError"
    assert partial.data.empty
    assert not partial.acquisitions
    adapter._raw_fetch = original
    result = adapter.fetch(query)
    assert result.complete and not result.data.empty
    assert result.cached_at is None


@pytest.mark.parametrize("fixture,table", [("cftc_adapter", "cot.tff"), ("dtcc_adapter", "dtcc.ppd")])
def test_bulk_partial_policy_propagates_transform_errors(request, fixture, table):
    from alphaforge.data.contracts import FetchPolicy

    adapter = request.getfixturevalue(fixture)
    adapter._raw_fetch = lambda *args: pd.DataFrame({"invalid": [1]})
    with pytest.raises(KeyError):
        adapter.fetch(Query(table, []), policy=FetchPolicy(allow_partial=True))


@pytest.mark.parametrize("changes", [{"columns": ["bogus"]}, {"vintage": "first"},
                                      {"vintage_id": "missing"}, {"grid": "monthly"}])
def test_bulk_adapter_rejects_unsupported_queries(cftc_adapter, dtcc_adapter, changes):
    for adapter, table in ((cftc_adapter, "cot.tff"), (dtcc_adapter, "dtcc.ppd")):
        args = dict(table=table, columns=["value"])
        args.update(changes)
        with pytest.raises(ValueError):
            adapter.fetch(Query(**args))


def test_bulk_empty_entity_selection_and_descriptions(cftc_adapter, dtcc_adapter):
    for adapter, table, precision in ((cftc_adapter, "cot.tff", "date"),
                                      (dtcc_adapter, "dtcc.ppd", "timestamp")):
        description = adapter.describe(table)
        assert description.result_kind == "revisions"
        assert description.supports_prefetch
        assert description.entity_discovery == "cached"
        empty = adapter.fetch(Query(table, [], entities=[]))
        assert empty.data.empty
        assert list(empty.data) == ["series_key", "obs_date", "asof_utc", "value", "source"]
        assert empty.availability_precision == precision
        assert empty.availability_basis == "release"


def test_bulk_optional_operations_without_cache_are_unsupported():
    from alphaforge.data.contracts import UnsupportedOperationError
    from alphaforge.data.sources.cftc import CFTCAdapter

    adapter = CFTCAdapter(raw_fetcher=lambda start, end: _raw_cot_df())
    assert not adapter.describe("cot.tff").supports_prefetch
    with pytest.raises(UnsupportedOperationError):
        adapter.prefetch("cot.tff")
    with pytest.raises(UnsupportedOperationError):
        adapter.list_entities("cot.tff")


# ---------------------------------------------------------------------------
# Transform tests (functions moved from positioning)
# ---------------------------------------------------------------------------


class TestCotTransform:
    def test_transform_shape(self):
        from alphaforge.data.transforms.cot_pit import cot_to_pit_observations

        df = _raw_cot_df()
        result = cot_to_pit_observations(df)
        # 2 entities × 2 dates × 5 metrics = 20 rows
        assert len(result) == 20

    def test_transform_columns(self):
        from alphaforge.data.transforms.cot_pit import cot_to_pit_observations

        df = _raw_cot_df()
        result = cot_to_pit_observations(df)
        assert list(result.columns) == ["series_key", "obs_date", "asof_utc", "value", "source"]

    def test_obs_date_is_tuesday(self):
        from alphaforge.data.transforms.cot_pit import cot_to_pit_observations

        df = _raw_cot_df()
        result = cot_to_pit_observations(df)
        # obs_date should be Tuesday (3 bdays before Friday pub date)
        for d in result["obs_date"]:
            assert pd.Timestamp(d).dayofweek == 1  # Tuesday

    def test_series_key_format(self):
        from alphaforge.data.transforms.cot_pit import cot_to_pit_observations

        df = _raw_cot_df()
        result = cot_to_pit_observations(df)
        assert any("cftc.cot.tff." in k for k in result["series_key"])

    def test_metric_filtering(self):
        from alphaforge.data.transforms.cot_pit import cot_to_pit_observations

        df = _raw_cot_df()
        result = cot_to_pit_observations(df, metrics=["net_positions"])
        assert len(result) == 4  # 2 entities × 2 dates × 1 metric

    def test_empty_input(self):
        from alphaforge.data.transforms.cot_pit import cot_to_pit_observations

        result = cot_to_pit_observations(pd.DataFrame())
        assert len(result) == 0


class TestDtccTransform:
    def test_transform_shape(self):
        from alphaforge.data.transforms.dtcc_pit import dtcc_daily_to_pit_observations

        df = _raw_dtcc_df()
        result = dtcc_daily_to_pit_observations(df)
        # 2 entities × 2 dates × 5 metrics = 20 rows
        assert len(result) == 20

    def test_transform_columns(self):
        from alphaforge.data.transforms.dtcc_pit import dtcc_daily_to_pit_observations

        df = _raw_dtcc_df()
        result = dtcc_daily_to_pit_observations(df)
        assert list(result.columns) == ["series_key", "obs_date", "asof_utc", "value", "source"]

    def test_series_key_format(self):
        from alphaforge.data.transforms.dtcc_pit import dtcc_daily_to_pit_observations

        df = _raw_dtcc_df()
        result = dtcc_daily_to_pit_observations(df)
        assert any("dtcc.ppd.daily." in k for k in result["series_key"])

    def test_transform_allows_custom_prefix_and_source_name(self):
        from alphaforge.data.transforms.dtcc_pit import dtcc_daily_to_pit_observations

        df = _raw_dtcc_family_df()
        result = dtcc_daily_to_pit_observations(
            df,
            key_prefix="dtcc.fx.",
            source_name="dtcc_ppd_fx",
        )

        assert result["series_key"].str.startswith("dtcc.fx.").all()
        assert result["source"].eq("dtcc_ppd_fx").all()


class TestMeltToPitFormat:
    def test_basic_melt(self):
        from alphaforge.data.transforms.utils import melt_to_pit_format

        df = pd.DataFrame(
            {
                "entity": ["A", "B"],
                "obs": pd.to_datetime(["2025-01-01", "2025-01-01"]),
                "asof": pd.to_datetime(["2025-01-02", "2025-01-02"]),
                "metric1": [10.0, 20.0],
                "metric2": [30.0, 40.0],
            }
        )
        result = melt_to_pit_format(
            df, entity_col="entity", obs_date_col="obs",
            asof_col="asof", value_vars=["metric1", "metric2"],
            key_prefix="test.", source_name="test_src",
        )
        assert len(result) == 4
        assert set(result["source"]) == {"test_src"}
        assert "test.A.metric1" in result["series_key"].values


# ---------------------------------------------------------------------------
# Adapter protocol conformance
# ---------------------------------------------------------------------------


@pytest.fixture
def cftc_adapter(tmp_path):
    from alphaforge.data.sources.cftc import CFTCAdapter

    conn = duckdb.connect(str(tmp_path / "cache.duckdb"))
    return CFTCAdapter(
        raw_fetcher=lambda start, end: _raw_cot_df(),
        cache_namespace="test-fixture", cache_conn=conn,
    )


@pytest.fixture
def dtcc_adapter(tmp_path):
    from alphaforge.data.sources.dtcc import DTCCAdapter

    conn = duckdb.connect(str(tmp_path / "cache.duckdb"))
    return DTCCAdapter(
        source=_StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_df()}),
        cache_namespace="test-fixture", cache_conn=conn,
    )


@pytest.fixture
def cftc_multi_adapter(tmp_path):
    from alphaforge.data.sources.cftc import CFTCAdapter

    conn = duckdb.connect(str(tmp_path / "cache.duckdb"))
    return CFTCAdapter(
        raw_fetchers={
            "cot.tff": lambda start, end: _raw_cot_df(),
            "cot.disagg": lambda start, end: _raw_disagg_cot_df(),
        },
        cache_namespace="test-fixture", cache_conn=conn,
    )


class TestCFTCAdapterProtocol:
    def test_is_source_adapter(self, cftc_adapter):
        assert isinstance(cftc_adapter, SourceAdapter)

    def test_source_name(self, cftc_adapter):
        assert cftc_adapter.source_name == "cftc"

    def test_datasets(self, cftc_adapter):
        assert "cot.tff" in cftc_adapter.datasets


class TestDTCCAdapterProtocol:
    def test_is_source_adapter(self, dtcc_adapter):
        assert isinstance(dtcc_adapter, SourceAdapter)

    def test_source_name(self, dtcc_adapter):
        assert dtcc_adapter.source_name == "dtcc"

    def test_datasets(self, dtcc_adapter):
        assert "dtcc.ppd" in dtcc_adapter.datasets

    def test_fetch_uses_internal_raw_source_query(self, tmp_path):
        from alphaforge.data.sources.dtcc import DTCCAdapter

        conn = duckdb.connect(str(tmp_path / "cache.duckdb"))
        source = _StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_df()})
        adapter = DTCCAdapter(source=source, cache_namespace="test-fixture", cache_conn=conn)

        q = Query(
            table="dtcc.ppd",
            columns=["value"],
            entities=["dtcc.ppd.daily.dtccppd.fx.eur.trade_count"],
            start="2025-01-01",
            end="2025-01-31",
            asof="2025-01-20",
        )
        result = adapter.fetch(q)

        assert len(source.queries) == 1
        raw_query = source.queries[0]
        assert raw_query.table == "dtcc.ppd.daily"
        assert raw_query.start == pd.Timestamp("2025-01-01", tz="UTC")
        assert raw_query.end == pd.Timestamp("2025-01-31", tz="UTC")
        assert not result.data.empty

    def test_prefetch_uses_internal_raw_source(self, tmp_path):
        from alphaforge.data.sources.dtcc import DTCCAdapter

        conn = duckdb.connect(str(tmp_path / "cache.duckdb"))
        source = _StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_df()})
        adapter = DTCCAdapter(source=source, cache_namespace="test-fixture", cache_conn=conn)

        manifest = adapter.prefetch(
            "dtcc.ppd",
            asof_range=(pd.Timestamp("2025-01-01").date(), pd.Timestamp("2025-01-31").date()),
        )

        assert len(source.queries) == 1
        assert source.queries[0].table == "dtcc.ppd.daily"
        assert manifest.dataset == "dtcc.ppd"
        assert manifest.source == "dtcc"
        assert manifest.row_count > 0


class TestDTCCAdapterBase:
    def test_base_supports_subclass_dataset_contract(self, tmp_path):
        from alphaforge.data.sources.dtcc import DTCCPPDAdapterBase
        from alphaforge.data.transforms.dtcc_pit import dtcc_daily_to_pit_observations

        class DemoDTCCAdapter(DTCCPPDAdapterBase):
            source_name = "dtcc_demo"
            datasets = frozenset({"dtcc.demo"})

            def _to_pit(self, dataset: str, raw_df: pd.DataFrame) -> pd.DataFrame:
                assert dataset == "dtcc.demo"
                return dtcc_daily_to_pit_observations(raw_df)

        conn = duckdb.connect(str(tmp_path / "cache.duckdb"))
        source = _StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_df()})
        adapter = DemoDTCCAdapter(source=source, cache_namespace="test-fixture", cache_conn=conn)

        result = adapter.fetch(
            Query(
                table="dtcc.demo",
                columns=["value"],
                entities=["dtcc.ppd.daily.dtccppd.fx.eur.trade_count"],
                asof="2025-01-20",
            )
        )

        assert result.source == "dtcc_demo"
        assert result.dataset == "dtcc.demo"
        assert not result.data.empty


class TestDTCCProductFamilyAdapters:
    def test_fx_adapter_filters_to_fx_entities(self, tmp_path):
        from alphaforge.data.sources.dtcc import DTCCFXAdapter

        conn = duckdb.connect(str(tmp_path / "cache.duckdb"))
        source = _StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_family_df()})
        adapter = DTCCFXAdapter(source=source, cache_namespace="test-fixture", cache_conn=conn)

        result = adapter.fetch(
            Query(
                table="dtcc.fx",
                columns=["value", "source"],
                entities=["dtcc.fx.dtccppd.fx.fx_forward.usd.1m.trade_count"],
                asof="2025-01-20",
            )
        )

        assert result.source == "dtcc_fx"
        assert not result.data.empty
        assert result.data["series_key"].str.startswith("dtcc.fx.").all()
        assert result.data["series_key"].str.contains(".fx.", regex=False).all()
        assert result.data["source"].eq("dtcc_ppd_fx").all()

    def test_irs_adapter_filters_to_interest_rate_swaps(self, tmp_path):
        from alphaforge.data.sources.dtcc import DTCCIRSAdapter

        conn = duckdb.connect(str(tmp_path / "cache.duckdb"))
        source = _StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_family_df()})
        adapter = DTCCIRSAdapter(source=source, cache_namespace="test-fixture", cache_conn=conn)

        result = adapter.fetch(
            Query(
                table="dtcc.irs",
                columns=["value", "source"],
                entities=["dtcc.irs.dtccppd.rates.interest_rate_swap.usd.5y.trade_count"],
                asof="2025-01-20",
            )
        )

        assert result.source == "dtcc_irs"
        assert not result.data.empty
        assert result.data["series_key"].str.startswith("dtcc.irs.").all()
        assert result.data["series_key"].str.contains("interest_rate_swap").all()
        assert not result.data["series_key"].str.contains("cross_currency_swap").any()
        assert result.data["source"].eq("dtcc_ppd_irs").all()

    def test_family_adapters_route_through_data_context(self, tmp_path):
        from alphaforge.data.context import DataContext
        from alphaforge.data.sources.dtcc import DTCCFXAdapter, DTCCIRSAdapter

        source = _StubDTCCSource({"dtcc.ppd.daily": _raw_dtcc_family_df()})
        fx = DTCCFXAdapter(source=source, cache_namespace="test-fixture", cache_conn=duckdb.connect(str(tmp_path / "fx.duckdb")))
        irs = DTCCIRSAdapter(
            source=source,
            cache_namespace="test-fixture", cache_conn=duckdb.connect(str(tmp_path / "irs.duckdb")),
        )

        ctx = DataContext.from_adapters(fx, irs, calendars={}, store=None)

        fx_result = ctx.load(
            "dtcc.fx",
            columns=["value"],
            entities=["dtcc.fx.dtccppd.fx.fx_forward.usd.1m.trade_count"],
            asof="2025-01-20",
        )
        irs_result = ctx.load(
            "dtcc.irs",
            columns=["value"],
            entities=["dtcc.irs.dtccppd.rates.interest_rate_swap.usd.5y.trade_count"],
            asof="2025-01-20",
        )

        assert ctx.default_sources == {"dtcc.fx": "dtcc_fx", "dtcc.irs": "dtcc_irs"}
        assert fx_result.source == "dtcc_fx"
        assert irs_result.source == "dtcc_irs"


# ---------------------------------------------------------------------------
# Adapter fetch (bulk behavior)
# ---------------------------------------------------------------------------


class TestCFTCAdapterFetch:
    def test_fetch_returns_pit_data(self, cftc_adapter):
        q = Query(
            table="cot.tff",
            columns=["value"],
            entities=["cftc.cot.tff.futures.eur.lev_money.cftc.net_positions"],
            asof="2025-01-20",
        )
        result = cftc_adapter.fetch(q)

        from alphaforge.data.types import FetchResult

        assert isinstance(result, FetchResult)
        assert result.source == "cftc"
        assert result.is_pit is True
        # Should filter to the requested series key
        assert len(result.data) > 0

    def test_fetch_filters_to_requested_entity(self, cftc_adapter):
        q = Query(
            table="cot.tff",
            columns=["value"],
            entities=["cftc.cot.tff.futures.eur.lev_money.cftc.net_positions"],
            asof="2025-01-20",
        )
        result = cftc_adapter.fetch(q)
        assert (
            result.data["series_key"] == "cftc.cot.tff.futures.eur.lev_money.cftc.net_positions"
        ).all()


class TestCFTCAdapterBulkCache:
    def test_bulk_fetch_caches_all_series(self, cftc_adapter):
        """First fetch triggers bulk load; second fetch for different series uses cache."""
        fetch_count = [0]
        original_fetcher = cftc_adapter._raw_fetcher

        def counting_fetcher(start, end):
            fetch_count[0] += 1
            return original_fetcher(start, end)

        cftc_adapter._raw_fetcher = counting_fetcher

        q1 = Query(
            table="cot.tff", columns=["value"],
            entities=["cftc.cot.tff.futures.eur.lev_money.cftc.net_positions"],
            asof="2025-01-20",
        )
        cftc_adapter.fetch(q1)
        assert fetch_count[0] == 1

        # Different series, same dataset — should use cache
        q2 = Query(
            table="cot.tff", columns=["value"],
            entities=["cftc.cot.tff.futures.gbp.lev_money.cftc.net_positions"],
            asof="2025-01-20",
        )
        result2 = cftc_adapter.fetch(q2)
        assert fetch_count[0] == 1  # No additional fetch
        assert result2.cached_at is not None
        assert len(result2.data) > 0

    def test_cache_hit_preserves_source_column(self, cftc_adapter):
        """Cache-hit path must return the lineage 'source' column identical to cache-miss."""
        q = Query(
            table="cot.tff", columns=["value", "source"],
            entities=["cftc.cot.tff.futures.eur.lev_money.cftc.net_positions"],
            asof="2025-01-20",
        )
        # First fetch (cache miss) — source column comes from cot_to_pit_observations
        miss_result = cftc_adapter.fetch(q)
        assert "source" in miss_result.data.columns, "cache-miss result must have 'source' column"
        assert miss_result.data["source"].eq("cftc_cot").all(), (
            "cache-miss source must be 'cftc_cot' for cot.tff dataset"
        )

        # Second fetch for same entity — cache hit
        hit_result = cftc_adapter.fetch(q)
        assert hit_result.cached_at is not None, "second fetch should be a cache hit"
        assert "source" in hit_result.data.columns, "cache-hit result must have 'source' column"
        assert hit_result.data["source"].eq("cftc_cot").all(), (
            "cache-hit source must equal cache-miss source for cot.tff dataset"
        )

    def test_cache_hit_preserves_disagg_source_column(self, cftc_multi_adapter):
        """Cache-hit path for disagg dataset must carry the correct 'cftc_cot_disagg' source."""
        q = Query(
            table="cot.disagg", columns=["value", "source"],
            entities=["cftc.cot.disagg.futures.wheat_srw.m_money.cftc.net_positions"],
            asof="2025-01-20",
        )
        # First fetch (cache miss)
        miss_result = cftc_multi_adapter.fetch(q)
        assert "source" in miss_result.data.columns
        assert miss_result.data["source"].eq("cftc_cot_disagg").all()

        # Second fetch (cache hit)
        hit_result = cftc_multi_adapter.fetch(q)
        assert hit_result.cached_at is not None
        assert "source" in hit_result.data.columns
        assert hit_result.data["source"].eq("cftc_cot_disagg").all()


class TestCFTCAdapterPrefetch:
    def test_prefetch_returns_manifest(self, cftc_adapter):
        manifest = cftc_adapter.prefetch("cot.tff")
        assert manifest.source == "cftc"
        assert manifest.dataset == "cot.tff"
        assert manifest.row_count > 0
        assert len(manifest.entity_keys) > 0


class TestCFTCAdapterMultipleDatasets:
    def test_declares_disagg_dataset(self, cftc_multi_adapter):
        assert "cot.tff" in cftc_multi_adapter.datasets
        assert "cot.disagg" in cftc_multi_adapter.datasets

    def test_fetch_disagg_dataset_uses_dataset_prefix(self, cftc_multi_adapter):
        q = Query(
            table="cot.disagg",
                columns=["value", "source"],
            entities=["cftc.cot.disagg.futures.wheat_srw.m_money.cftc.net_positions"],
            asof="2025-01-20",
        )
        result = cftc_multi_adapter.fetch(q)
        assert not result.data.empty
        assert (
            result.data["series_key"]
            == "cftc.cot.disagg.futures.wheat_srw.m_money.cftc.net_positions"
        ).all()
        assert result.data["source"].eq("cftc_cot_disagg").all()

    def test_prefetch_disagg_returns_manifest(self, cftc_multi_adapter):
        manifest = cftc_multi_adapter.prefetch("cot.disagg")
        assert manifest.source == "cftc"
        assert manifest.dataset == "cot.disagg"
        assert manifest.row_count > 0
