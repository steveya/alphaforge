"""Provider acquisition, configuration isolation and durable PIT history compose."""

import json

import pandas as pd

from alphaforge import DataContext, ingest_fetch_result
from alphaforge.data.sources.dtcc import DTCCAdapter
from alphaforge.store.duckdb_parquet import DuckDBParquetStore


class ConfiguredRawSource:
    name = "configured_dtcc"

    def __init__(self, multiplier):
        self.multiplier = multiplier
        self.calls = 0

    def schemas(self):
        return {}

    def fetch(self, query):
        self.calls += 1
        return pd.DataFrame({
            "date": pd.to_datetime(["2025-01-01"] * 2),
            "entity_id": ["dtccppd.fx.eur"] * 2,
            "asof_utc": pd.to_datetime(["2025-01-02T09:00Z", "2025-01-03T15:00Z"]),
            "trade_count": [self.multiplier, 2 * self.multiplier],
        })


def test_configured_acquisitions_require_explicit_promotion_to_pit(tmp_path):
    store = DuckDBParquetStore(root=str(tmp_path))
    first, second = ConfiguredRawSource(1), ConfiguredRawSource(10)
    ctx = DataContext.from_adapters(
        store=store,
        named_adapters={
            "first": DTCCAdapter(source=first, cache_conn=store.conn(), cache_namespace="first"),
            "second": DTCCAdapter(source=second, cache_conn=store.conn(), cache_namespace="second"),
        },
    )
    entity = "dtcc.ppd.daily.dtccppd.fx.eur.trade_count"
    args = {"columns": ["value"], "entities": [entity], "asof": "2025-01-04"}
    fresh = ctx.load("dtcc.ppd", source="first", **args)
    cached = ctx.load("dtcc.ppd", source="first", **args)
    independent = ctx.load("dtcc.ppd", source="second", **args)
    assert fresh.data.value.tolist() == [1, 2]
    assert independent.data.value.tolist() == [10, 20]
    assert first.calls == second.calls == 1
    pd.testing.assert_frame_equal(fresh.data, cached.data)
    assert cached.adapter_name == "first"
    assert cached.acquisitions[0].cache_namespace == "first"
    assert ctx.pit.conn.execute("SELECT count(*) FROM pit_observations").fetchone()[0] == 0

    series_key = "research.eur.trades"
    first_release = pd.Timestamp("2025-01-02T09:00Z")
    second_release = pd.Timestamp("2025-01-03T15:00Z")
    microsecond = pd.Timedelta(microseconds=1)
    for result in (fresh, cached):
        assert ingest_fetch_result(ctx.pit, result, series_key_map={entity: series_key}) == 2
        assert ctx.pit.conn.execute("SELECT count(*) FROM pit_observations").fetchone()[0] == 2
        assert ctx.pit.get_snapshot(series_key, first_release - microsecond).empty
        assert ctx.pit.get_snapshot(series_key, first_release).iloc[0] == 1
        assert ctx.pit.get_snapshot(series_key, second_release - microsecond).iloc[0] == 1
        assert ctx.pit.get_snapshot(series_key, second_release).iloc[0] == 2
    lineage = json.loads(ctx.pit.conn.execute("SELECT meta_json FROM pit_observations LIMIT 1").fetchone()[0])
    assert lineage["fetch_result"]["adapter_name"] == "first"
    assert lineage["fetch_result"]["acquisitions"][0]["cache_namespace"] == "first"
