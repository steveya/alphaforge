"""Phase 2 – CacheLayer for unified data caching.

TDD: tests written BEFORE implementation.

The CacheLayer wraps a DuckDB connection and provides store/lookup for both
PIT data (pit_observations table) and non-PIT data (market_observations table),
plus a cache_manifest table for tracking freshness.
"""

from __future__ import annotations

import json
import warnings
from datetime import timedelta
from hashlib import sha256
from uuid import UUID

import duckdb
import pandas as pd
import pytest


@pytest.fixture
def cache(tmp_path):
    """CacheLayer backed by a temporary DuckDB database."""
    from alphaforge.data.cache_layer import CacheLayer

    conn = duckdb.connect(str(tmp_path / "test.duckdb"))
    return CacheLayer(conn)


def test_namespace_is_public_and_read_only(cache):
    from alphaforge.data.cache_layer import CacheLayer

    assert cache.namespace == "default"
    configured = CacheLayer(duckdb.connect(), namespace="provider:configuration:v1")
    assert configured.namespace == "provider:configuration:v1"
    with pytest.raises(AttributeError):
        configured.namespace = "other"


def _pit_df():
    """PIT DataFrame: two obs_dates, each with two revisions, from 'cftc'."""
    return pd.DataFrame(
        {
            "series_key": ["cot.tff.eur.net"] * 4,
            "obs_date": pd.to_datetime(
                ["2025-01-31", "2025-01-31", "2025-02-28", "2025-02-28"]
            ),
            "asof_utc": pd.to_datetime(
                ["2025-02-07", "2025-02-14", "2025-03-07", "2025-03-14"]
            ),
            "value": [1.0, 1.1, 2.0, 2.1],
        }
    )


def _market_df():
    """Non-PIT market DataFrame: daily prices for one ticker."""
    return pd.DataFrame(
        {
            "series_key": ["SPY"] * 3,
            "obs_date": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"]),
            "value": [480.0, 482.5, 479.0],
        }
    )


@pytest.mark.parametrize("retain", [False, True])
def test_adapter_receipt_preserves_exact_payload_and_manifest(tmp_path, monkeypatch, retain):
    from alphaforge.data import acquisition
    from alphaforge.data.cache_layer import CacheLayer, record_adapter_acquisition
    from alphaforge.data.contracts import DatasetContract
    from alphaforge.data.query import Query

    acquisition_id = UUID(int=1)
    monkeypatch.setattr(acquisition, "uuid4", lambda: acquisition_id)
    path = str(tmp_path / "receipt.duckdb")
    frame = _pit_df().iloc[[0, 0, 2]].assign(value=[1.0, 1.05, 2.0])
    payload = frame.iloc[[1, 2]].to_parquet(index=False)
    entity = "cot.tff.eur.net"
    query = Query(
        "fixture.revisions", ["value"], start=pd.Timestamp("2025-01-01"),
        end=pd.Timestamp("2025-03-31"), asof=pd.Timestamp("2025-03-10"),
        entities=[entity, "other"],
    )
    contract = DatasetContract(
        frozenset({"value"}), "revisions", availability_basis="release",
        availability_precision="timestamp", supports_asof=True,
    )
    expected = json.dumps({
        "acquisition_id": acquisition_id.hex,
        "source": "fixture",
        "dataset": "fixture.revisions",
        "configured_source_id": sha256(
            b'["fixture", "cache-scope"]' if retain else b'["fixture", "adapter-scope"]'
        ).hexdigest(),
        "acquired_at_utc": "2025-03-11T04:00:00+00:00",
        "payload_kind": "normalized_parquet",
        "payload_sha256": sha256(payload).hexdigest(),
        "parser_version": "fixture:2",
        "schema_version": 1,
        "result_kind": "revisions",
        "availability_basis": "release",
        "availability_precision": "timestamp",
        "requested_start": "2025-01-01T00:00:00+00:00",
        "requested_end": "2025-03-31T00:00:00+00:00",
        "requested_asof": "2025-03-10T00:00:00+00:00",
        "requested_entities": [entity],
        "observed_start": "2025-01-31T00:00:00+00:00",
        "observed_end": "2025-02-28T00:00:00+00:00",
        "observed_entities": [entity],
        "row_count": 2,
        "units": [["value", "contracts"]],
        "retention": "replaceable_cache" if retain else "none",
        "manifest_version": 1,
    }, sort_keys=True, separators=(",", ":"))

    with duckdb.connect(path) as conn:
        cache = CacheLayer(conn, namespace="cache-scope")
        manifest = record_adapter_acquisition(
            frame, query=query, source="fixture", namespace="adapter-scope", contract=contract,
            parser_version="fixture:2", acquired_at=pd.Timestamp("2025-03-11T06:00:00+02:00"),
            cache=cache if retain else None, series_key=entity, variant="frozen",
            units=(("value", "contracts"),),
        )
        assert manifest.to_json() == expected
        assert acquisition.AcquisitionManifest.from_json(expected) == manifest
        rows = conn.execute("SELECT payload, acquisition_manifest FROM cache_fetches").fetchall()
        assert rows == ([(payload, expected)] if retain else [])

    if retain:
        with duckdb.connect(path) as conn:
            cache = CacheLayer(conn, namespace="cache-scope")
            assert cache.get_acquisition_manifest(acquisition_id.hex) == manifest
            hit = cache.lookup_fetch_with_manifest(
                query=query, source="fixture", is_pit=True, series_key=entity, variant="frozen",
            )
            assert hit is not None and hit[2] == manifest
            assert hit[0]["value"].tolist() == [1.05, 2.0]


# ---------------------------------------------------------------------------
# Store / Lookup basics
# ---------------------------------------------------------------------------


class TestCacheStorePIT:
    def test_store_and_lookup(self, cache):
        df = _pit_df()
        cache.store(
            df, dataset="cot.tff", source="cftc", is_pit=True,
        )
        result = cache.lookup(
            series_key="cot.tff.eur.net",
            dataset="cot.tff",
            source="cftc",
            is_pit=True,
        )
        assert result is not None
        data, cached_at = result
        assert len(data) == 4
        assert cached_at is not None

    def test_lookup_filters_series_key(self, cache):
        df = _pit_df()
        # Add a second series
        df2 = df.copy()
        df2["series_key"] = "cot.tff.gbp.net"
        df2["value"] = [10.0, 10.1, 20.0, 20.1]
        combined = pd.concat([df, df2], ignore_index=True)
        cache.store(combined, dataset="cot.tff", source="cftc", is_pit=True)

        result = cache.lookup(
            series_key="cot.tff.eur.net",
            dataset="cot.tff",
            source="cftc",
            is_pit=True,
        )
        assert result is not None
        data, _ = result
        assert (data["series_key"] == "cot.tff.eur.net").all()
        assert len(data) == 4


class TestCacheStoreMarket:
    def test_store_and_lookup(self, cache):
        df = _market_df()
        cache.store(df, dataset="market.ohlcv", source="tiingo", is_pit=False)
        result = cache.lookup(
            series_key="SPY",
            dataset="market.ohlcv",
            source="tiingo",
            is_pit=False,
        )
        assert result is not None
        data, cached_at = result
        assert len(data) == 3
        assert cached_at is not None


class TestCacheLookupMiss:
    def test_returns_none_on_miss(self, cache):
        result = cache.lookup(
            series_key="NONEXISTENT",
            dataset="gdp",
            source="fred",
            is_pit=True,
        )
        assert result is None


class TestCacheSourceIsolation:
    def test_cftc_cached_not_returned_for_bloomberg(self, cache):
        df = _pit_df()
        cache.store(df, dataset="cot.tff", source="cftc", is_pit=True)

        # Same series_key, different source → miss
        result = cache.lookup(
            series_key="cot.tff.eur.net",
            dataset="cot.tff",
            source="bloomberg",
            is_pit=True,
        )
        assert result is None


# ---------------------------------------------------------------------------
# Staleness
# ---------------------------------------------------------------------------


class TestCacheStaleness:
    def test_within_threshold_no_warning(self, cache):
        df = _market_df()
        cache.store(df, dataset="market.ohlcv", source="tiingo", is_pit=False)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = cache.lookup(
                series_key="SPY",
                dataset="market.ohlcv",
                source="tiingo",
                is_pit=False,
                max_staleness=timedelta(hours=24),
            )
            stale_warnings = [
                x for x in w if issubclass(x.category, UserWarning)
                and "stale" in str(x.message).lower()
            ]
            assert len(stale_warnings) == 0
        assert result is not None

    def test_exceeds_threshold_emits_warning(self, cache):
        from alphaforge.data.types import StaleDataWarning

        df = _market_df()
        cache.store(df, dataset="market.ohlcv", source="tiingo", is_pit=False)

        # Force the cached_at to be old by manipulating the manifest
        cache._force_manifest_age(
            dataset="market.ohlcv",
            source="tiingo",
            age=timedelta(hours=25),
        )

        with pytest.warns(StaleDataWarning):
            result = cache.lookup(
                series_key="SPY",
                dataset="market.ohlcv",
                source="tiingo",
                is_pit=False,
                max_staleness=timedelta(hours=24),
            )
        # Still returns data (warn, don't raise)
        assert result is not None

    def test_zero_staleness_forces_miss(self, cache):
        df = _market_df()
        cache.store(df, dataset="market.ohlcv", source="tiingo", is_pit=False)

        result = cache.lookup(
            series_key="SPY",
            dataset="market.ohlcv",
            source="tiingo",
            is_pit=False,
            max_staleness=timedelta(0),
        )
        assert result is None


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


class TestCacheManifest:
    def test_manifest_written_on_store(self, cache):
        df = _pit_df()
        cache.store(df, dataset="cot.tff", source="cftc", is_pit=True)

        manifest = cache.get_manifest(dataset="cot.tff", source="cftc")
        assert manifest is not None
        assert manifest.dataset == "cot.tff"
        assert manifest.source == "cftc"
        assert manifest.row_count == 4
        assert "cot.tff.eur.net" in manifest.entity_keys

    def test_manifest_query_miss(self, cache):
        manifest = cache.get_manifest(dataset="nonexistent", source="fred")
        assert manifest is None

    def test_manifest_updated_on_re_store(self, cache):
        df = _market_df()
        cache.store(df, dataset="market.ohlcv", source="tiingo", is_pit=False)
        m1 = cache.get_manifest(dataset="market.ohlcv", source="tiingo")

        # Store again with more data
        df2 = pd.DataFrame(
            {
                "series_key": ["AAPL"] * 2,
                "obs_date": pd.to_datetime(["2025-01-02", "2025-01-03"]),
                "value": [190.0, 191.0],
            }
        )
        cache.store(df2, dataset="market.ohlcv", source="tiingo", is_pit=False)
        m2 = cache.get_manifest(dataset="market.ohlcv", source="tiingo")

        assert m2 is not None
        assert m1 is not None
        # Row count should reflect accumulated data
        assert m2.row_count >= m1.row_count
        assert m2.populated_at >= m1.populated_at


# ---------------------------------------------------------------------------
# PIT vs non-PIT dispatch
# ---------------------------------------------------------------------------


class TestCacheTableRouting:
    def test_pit_goes_to_pit_table(self, cache):
        df = _pit_df()
        cache.store(df, dataset="cot.tff", source="cftc", is_pit=True)

        # Verify data is in the pit-specific table
        count = cache._conn.execute(
            "SELECT COUNT(*) FROM cache_pit_observations "
            "WHERE source = 'cftc'"
        ).fetchone()[0]
        assert count == 4

    def test_market_goes_to_market_table(self, cache):
        df = _market_df()
        cache.store(df, dataset="market.ohlcv", source="tiingo", is_pit=False)

        count = cache._conn.execute(
            "SELECT COUNT(*) FROM cache_market_observations "
            "WHERE source = 'tiingo'"
        ).fetchone()[0]
        assert count == 3


@pytest.mark.parametrize("is_pit", [False, True])
def test_refresh_replaces_observation_identity(cache, is_pit):
    original = _pit_df() if is_pit else _market_df()
    kwargs = dict(dataset="test", source="test", is_pit=is_pit)
    cache.store(original, **kwargs)
    updated = original.iloc[:1].copy()
    updated["value"] = 99.0
    cache.store(pd.concat([updated, updated]), **kwargs)

    result = cache.lookup(series_key=original.series_key.iloc[0], **kwargs)
    assert result is not None
    frame, _ = result
    assert len(frame) == len(original)
    keys = ["series_key", "obs_date"] + (["asof_utc"] if is_pit else [])
    assert not frame.duplicated(keys).any()
    assert frame.loc[frame.obs_date.eq(original.obs_date.iloc[0]), "value"].iloc[0] == 99
    assert cache.get_manifest(dataset="test", source="test").row_count == len(original)


def test_failed_refresh_rolls_back_rows_and_manifest(cache):
    frame = _market_df()
    cache.store(frame, dataset="market.ohlcv", source="tiingo", is_pit=False)
    invalid = frame.copy()
    invalid.loc[0, "obs_date"] = pd.NaT
    with pytest.raises(duckdb.ConstraintException):
        cache.store(invalid, dataset="market.ohlcv", source="tiingo", is_pit=False)
    found, _ = cache.lookup(series_key="SPY", dataset="market.ohlcv", source="tiingo", is_pit=False)
    pd.testing.assert_frame_equal(found, frame, check_dtype=False)
    assert cache.get_manifest(dataset="market.ohlcv", source="tiingo").row_count == len(frame)


def test_acquisition_staleness_is_per_entity(cache):
    from alphaforge.data.query import Query
    from alphaforge.data.types import StaleDataWarning

    query = Query("market.ohlcv", ["value"])
    frame = _market_df()
    cache.store_fetch(frame, query=query, source="tiingo", is_pit=False, series_key="SPY")
    cache._force_manifest_age(dataset=query.table, source="tiingo", age=timedelta(days=2))
    cache.store_fetch(frame.assign(series_key="AAPL"), query=query, source="tiingo", is_pit=False, series_key="AAPL")
    with pytest.warns(StaleDataWarning):
        old = cache.lookup_fetch(query=query, source="tiingo", is_pit=False, series_key="SPY", max_staleness=timedelta(days=1))
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        new = cache.lookup_fetch(query=query, source="tiingo", is_pit=False, series_key="AAPL", max_staleness=timedelta(days=1))
    assert not captured
    assert new[1] > old[1]


def test_legacy_write_invalidates_acquired_frames(cache):
    from alphaforge.data.query import Query

    query = Query("market.ohlcv", ["value"])
    kwargs = dict(query=query, source="tiingo", is_pit=False, series_key="SPY")
    cache.store_fetch(_market_df(), **kwargs)
    cache.store(_market_df().assign(value=99.0), dataset=query.table, source="tiingo", is_pit=False)
    assert cache.lookup_fetch(**kwargs) is None


@pytest.mark.parametrize("first_bulk", [True, False])
def test_bulk_and_entity_acquisitions_invalidate_each_other(cache, first_bulk):
    from alphaforge.data.query import Query

    query = Query("market.ohlcv", ["value"])
    kwargs = dict(query=query, source="tiingo", is_pit=False)
    old_key, new_key = (None, "SPY") if first_bulk else ("SPY", None)
    cache.store_fetch(_market_df(), series_key=old_key, **kwargs)
    cache.store_fetch(_market_df().assign(value=99.0), series_key=new_key, **kwargs)
    assert cache.lookup_fetch(series_key=old_key, **kwargs) is None
    assert cache.lookup_fetch(series_key=new_key, **kwargs)[0].value.tolist() == [99.0] * 3


@pytest.mark.parametrize("is_pit", [False, True])
def test_namespaces_isolate_payloads_observations_and_manifests(is_pit):
    from alphaforge.data.cache_layer import CacheLayer
    from alphaforge.data.query import Query

    conn = duckdb.connect()
    default = CacheLayer(conn)
    configured = CacheLayer(conn, namespace="configured-source")
    other = CacheLayer(conn, namespace="other-source")
    frame = _pit_df() if is_pit else _market_df()
    query = Query("test", ["value"])
    kwargs = dict(query=query, source="provider", is_pit=is_pit)
    default.store_fetch(frame, **kwargs)
    assert configured.lookup_fetch(**kwargs) is None
    assert configured.get_manifest(dataset="test", source="provider") is None
    configured.store_fetch(frame.assign(value=99.0), **kwargs)
    other.store_fetch(frame.iloc[:1].assign(series_key="other", value=11.0), **kwargs)

    for layer, values, keys, count in [
        (default, frame.value.tolist(), [frame.series_key.iloc[0]], len(frame)),
        (configured, [99.0] * len(frame), [frame.series_key.iloc[0]], len(frame)),
        (other, [11.0], ["other"], 1),
    ]:
        found, _ = layer.lookup_fetch(**kwargs)
        assert found.value.tolist() == values
        observed, _ = layer.lookup(
            series_key=keys[0], dataset="test", source="provider", is_pit=is_pit
        )
        assert observed.value.tolist() == values
        assert "namespace" not in observed
        manifest = layer.get_manifest(dataset="test", source="provider")
        assert manifest.source == "provider"
        assert manifest.entity_keys == keys
        assert manifest.row_count == count


def test_namespaces_isolate_invalidation_and_freshness():
    from alphaforge.data.cache_layer import CacheLayer
    from alphaforge.data.query import Query

    conn = duckdb.connect()
    first = CacheLayer(conn, namespace="first")
    second = CacheLayer(conn, namespace="second")
    query = Query("market.ohlcv", ["value"])
    kwargs = dict(query=query, source="provider", is_pit=False)
    for layer in (first, second):
        layer.store_fetch(_market_df(), **kwargs)
    second_time = second.lookup_fetch(**kwargs)[1]

    first._force_manifest_age(dataset=query.table, source="provider", age=timedelta(days=2))
    assert second.lookup_fetch(**kwargs)[1] == second_time
    assert second.get_manifest(dataset=query.table, source="provider").populated_at > (
        first.get_manifest(dataset=query.table, source="provider").populated_at
    )

    first.store_fetch(_market_df().assign(value=22.0), **kwargs)
    assert second.lookup_fetch(**kwargs)[0].value.tolist() == _market_df().value.tolist()
    first.store(_market_df().assign(value=33.0), dataset=query.table, source="provider", is_pit=False)
    assert first.lookup_fetch(**kwargs) is None
    assert second.lookup_fetch(**kwargs)[1] == second_time


def test_namespaces_migrate_legacy_database_without_relabeling_sources(tmp_path):
    from alphaforge.data.cache_layer import CacheLayer
    from alphaforge.data.query import Query

    database = str(tmp_path / "legacy-cache.duckdb")
    conn = duckdb.connect(database)
    conn.execute("""
        CREATE TABLE cache_market_observations (
            series_key TEXT NOT NULL, obs_date TIMESTAMP NOT NULL, value DOUBLE,
            source TEXT NOT NULL, dataset TEXT NOT NULL
        );
        CREATE TABLE cache_manifest (
            dataset TEXT NOT NULL, source TEXT NOT NULL, populated_at TIMESTAMP NOT NULL,
            row_count INTEGER NOT NULL, entity_keys TEXT, min_obs_date TIMESTAMP,
            max_obs_date TIMESTAMP, UNIQUE(dataset, source)
        );
        CREATE TABLE cache_fetches (
            dataset TEXT NOT NULL, source TEXT NOT NULL, series_key TEXT,
            is_pit BOOLEAN NOT NULL, variant TEXT NOT NULL, range_start TIMESTAMP,
            range_end TIMESTAMP, populated_at TIMESTAMP NOT NULL, payload BLOB NOT NULL
        );
    """)
    frame = _market_df().iloc[:1]
    conn.execute(
        "INSERT INTO cache_market_observations VALUES ('SPY', '2025-01-02', 480, 'provider', 'market.ohlcv')"
    )
    conn.execute(
        "INSERT INTO cache_manifest VALUES ('market.ohlcv', 'provider', '2025-02-01', 1, 'SPY', '2025-01-02', '2025-01-02')"
    )
    conn.execute(
        "INSERT INTO cache_fetches VALUES ('market.ohlcv', 'provider', NULL, FALSE, '', NULL, NULL, '2025-02-01', ?)",
        [frame.to_parquet(index=False)],
    )

    default = CacheLayer(conn)
    configured = CacheLayer(conn, namespace="configured")
    query = Query("market.ohlcv", ["value"])
    kwargs = dict(query=query, source="provider", is_pit=False)
    assert default.lookup_fetch(**kwargs)[0].value.tolist() == [480.0]
    assert default.lookup(series_key="SPY", dataset=query.table, source="provider", is_pit=False)[0].value.tolist() == [480.0]
    assert default.get_manifest(dataset=query.table, source="provider").row_count == 1
    assert configured.lookup_fetch(**kwargs) is None
    configured.store_fetch(frame.assign(value=99.0), **kwargs)
    conn.close()

    reopened = duckdb.connect(database)
    default = CacheLayer(reopened)
    configured = CacheLayer(reopened, namespace="configured")
    assert default.lookup_fetch(**kwargs)[0].value.tolist() == [480.0]
    assert configured.lookup_fetch(**kwargs)[0].value.tolist() == [99.0]
    assert default.get_manifest(dataset=query.table, source="provider").source == "provider"
    assert configured.get_manifest(dataset=query.table, source="provider").source == "provider"
    reopened.close()


@pytest.mark.parametrize(
    ("mode", "max_age", "expected_hit", "expected_warning"),
    [
        ("reuse", timedelta(days=1), False, False),
        ("reuse", timedelta(days=3), True, False),
        ("reuse", None, True, False),
        ("allow_stale", timedelta(days=1), True, True),
        ("allow_stale", timedelta(days=3), True, False),
        ("refresh", None, False, False),
    ],
)
def test_explicit_acquisition_cache_policy(cache, mode, max_age, expected_hit, expected_warning):
    from alphaforge.data.contracts import FetchPolicy
    from alphaforge.data.query import Query
    from alphaforge.data.types import StaleDataWarning

    query = Query("market.ohlcv", ["value"])
    kwargs = dict(query=query, source="tiingo", is_pit=False)
    cache.store_fetch(_market_df(), **kwargs)
    cache._force_manifest_age(dataset=query.table, source="tiingo", age=timedelta(days=2))
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        found = cache.lookup_fetch(**kwargs, policy=FetchPolicy(cache_mode=mode, max_age=max_age))
    assert (found is not None) is expected_hit
    assert any(issubclass(item.category, StaleDataWarning) for item in captured) is expected_warning


def test_explicit_policy_and_legacy_staleness_cannot_conflict(cache):
    from alphaforge.data.contracts import FetchPolicy
    from alphaforge.data.query import Query

    with pytest.raises(ValueError):
        cache.lookup_fetch(
            query=Query("market.ohlcv", ["value"]), source="tiingo", is_pit=False,
            policy=FetchPolicy(), max_staleness=timedelta(days=1),
        )


def test_filter_observations_empty_entity_selection_is_empty():
    from alphaforge.data.cache_layer import filter_observations
    from alphaforge.data.query import Query

    result = filter_observations(_market_df(), Query("market.ohlcv", ["value"], entities=[]))
    assert result.empty
    assert list(result.columns) == list(_market_df().columns)


def test_cache_rejects_coverage_widened_by_timestamp_precision(cache):
    from dataclasses import replace

    from alphaforge.data.query import Query

    base = pd.Timestamp("2025-01-01", tz="UTC")
    middle = base + pd.Timedelta(nanoseconds=500)
    query = Query("market.ohlcv", ["value"], start=middle, end=middle + pd.Timedelta(days=1))
    cache.store_fetch(_market_df().iloc[:0], query=query, source="tiingo", is_pit=False)
    for wider in (replace(query, start=base), replace(query, end=query.end.ceil("us"))):
        assert cache.lookup_fetch(query=wider, source="tiingo", is_pit=False) is None


def test_cache_manifest_preserves_entity_keys_containing_commas(cache):
    frame = _market_df().iloc[:1].assign(series_key="BRK,A")
    cache.store(frame, dataset="market.ohlcv", source="provider", is_pit=False)
    assert cache.get_manifest(dataset="market.ohlcv", source="provider").entity_keys == ["BRK,A"]
