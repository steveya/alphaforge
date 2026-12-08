from __future__ import annotations

import json
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

from alphaforge.data.public_web.eia import EIADataSource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_eia_source_fetch() -> None:
    payload = {"response": {"data": [{"period": "2020-01-01", "value": "61.2"}]}}
    http = FakeHttpClient({"petroleum/pri/spt": json.dumps(payload).encode()})
    src = EIADataSource(
        api_key="k",
        http_client=http,
        registry_entries=[
            {"entity_id": "EIA:TEST", "route": "petroleum/pri/spt", "params": {}}
        ],
    )
    df = src.fetch(Query(table="eia_series", columns=["value"], entities=["EIA:TEST"]))
    assert not df.empty


def test_eia_pages_month_end_range_and_uses_only_the_requested_value() -> None:
    class MonthlyClient:
        def __init__(self):
            self.params = []

        def get_bytes(self, *, url, **kwargs):
            params = parse_qs(urlsplit(url).query)
            self.params.append(params)
            if params["start"] != ["2020-01"]:
                return b'{"response":{"total":"0","data":[]}}'
            offset = int(params.get("offset", [0])[0])
            rows = [
                {"period": "2020-01", "area": 10, "price": 50},
                {"period": "2020-02", "area": 11, "price": None},
            ]
            return json.dumps({"response": {"total": "2", "data": rows[offset:offset + 1]}}).encode()

    client = MonthlyClient()
    src = EIADataSource(api_key="k", http_client=client, registry_entries=[{
        "entity_id": "EIA:TEST", "route": "route", "params": {"frequency": "monthly", "data": ["price"]},
    }])
    df = src.fetch(Query(src.TABLE, ["value"], start="2020-01-31", end="2020-02-29",
                         entities=["EIA:TEST"]))
    assert df["date"].tolist() == list(pd.to_datetime(["2020-01-31", "2020-02-29"], utc=True))
    assert df["value"].iloc[0] == 50
    assert pd.isna(df["value"].iloc[1])
    assert [int(params.get("offset", [0])[0]) for params in client.params] == [0, 1]
    assert client.params[1]["data[]"] == ["price"]


def test_eia_cutoff_uses_retrieval_time_of_each_page(monkeypatch) -> None:
    older = pd.Timestamp("2025-01-06T12:00Z")
    newer = pd.Timestamp("2025-01-07T12:00Z")

    class PagedClient:
        def get_bytes(self, *, url, **kwargs):
            offset = int(parse_qs(urlsplit(url).query).get("offset", [0])[0])
            data = [{"period": "2020-01", "price": 50}, {"period": "2020-02", "price": 60}]
            return json.dumps({"response": {"total": 2, "data": data[offset:offset + 1]}}).encode()

    client = PagedClient()
    source = EIADataSource(api_key="k", http_client=client, registry_entries=[{
        "entity_id": "EIA:TEST", "route": "route", "params": {"frequency": "monthly", "data": ["price"]},
    }])

    def get_response(*, url, **kwargs):
        offset = int(parse_qs(urlsplit(url).query).get("offset", [0])[0])
        return client.get_bytes(url=url, **kwargs), (newer, older)[offset]

    monkeypatch.setattr(source, "_get_response", get_response, raising=False)
    monkeypatch.setattr(source, "_now_fn", lambda: newer)
    selected = source.fetch(Query(source.TABLE, ["value"], entities=["EIA:TEST"], asof=older))
    assert selected["value"].tolist() == [60]
    assert selected["asof_utc"].tolist() == [older]
    full = source.fetch(Query(source.TABLE, ["value"], entities=["EIA:TEST"], asof=newer))
    assert full["value"].tolist() == [50, 60]
    assert full["asof_utc"].tolist() == [newer, older]


def test_eia_rejects_duplicate_observations_across_pages() -> None:
    class OverlappingPages:
        def get_bytes(self, *, url, **kwargs):
            params = parse_qs(urlsplit(url).query)
            offset = int(params.get("offset", [0])[0])
            return json.dumps({"response": {"total": 2, "data": [
                {"period": "2020-01-01", "series": "RWTC", "value": 100 + offset},
            ]}}).encode()

    source = EIADataSource(api_key="k", http_client=OverlappingPages())
    query = Query(source.TABLE, ["value"], entities=["EIA:CRUDE:WTI:SPOT_D"])

    with pytest.raises(ValueError, match="duplicate observation date"):
        source.fetch(query)


@pytest.mark.parametrize(("entity", "route", "series"), [
    ("EIA:CRUDE:WTI:SPOT_D", "petroleum/pri/spt", "RWTC"),
    ("EIA:GASOLINE:US:W", "petroleum/pri/gnd", "EMM_EPMR_PTE_NUS_DPG"),
])
def test_eia_registry_selects_one_provider_series(entity, route, series) -> None:
    class Client:
        def get_bytes(self, *, url, **kwargs):
            path = urlsplit(url)
            assert path.path == f"/v2/{route}/data/"
            assert parse_qs(path.query)["facets[series][]"] == [series]
            return json.dumps({"response": {"data": [
                {"period": "2020-02-03", "series": series, "value": "8.4"}
            ]}}).encode()

    src = EIADataSource(api_key="k", http_client=Client())
    df = src.fetch(Query(src.TABLE, ["value"], entities=[entity]))
    assert df["value"].tolist() == [8.4]
