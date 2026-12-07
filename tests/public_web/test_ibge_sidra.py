from __future__ import annotations

import json

import pandas as pd

from alphaforge.data.public_web.ibge_sidra import IBGESidraDataSource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_ibge_sidra_source_fetch() -> None:
    payload = [{"D3C": "202001", "V": "0.21"}]
    http = FakeHttpClient({"sidra": json.dumps(payload).encode()})
    src = IBGESidraDataSource(
        http_client=http,
        registry_entries=[
            {"entity_id": "IBGE:TEST", "url": "https://example.com/sidra"}
        ],
    )
    df = src.fetch(
        Query(table="ibge_sidra_series", columns=["value"], entities=["IBGE:TEST"])
    )
    assert len(df) == 1


def test_ibge_brazil_request_has_geography_and_value_never_supplies_date() -> None:
    rows = [
        {"D3C": "Mês (Código)", "V": "Valor"},
        {"D3C": "202001", "V": 0},
        {"V": "202002"},
    ]
    src = IBGESidraDataSource(http_client=FakeHttpClient({
        "/t/1737/n1/1/v/63/p/all": json.dumps(rows).encode(),
    }))
    df = src.fetch(Query(src.TABLE, ["value"], entities=["IBGE:IPCA:ALL_ITEMS:RATE"]))
    assert df["date"].tolist() == [pd.Timestamp("2020-01-31", tz="UTC")]
    assert df["value"].tolist() == [0]


def test_ibge_escapes_period_selector_with_spaces() -> None:
    src = IBGESidraDataSource(
        http_client=FakeHttpClient({"/t/1737/n1/1/v/63/p/last%2012": b"[]"}),
        registry_entries=[
            {"entity_id": "IBGE:TEST", "table": "1737", "variable": "63", "period": "last 12"}
        ],
    )
    assert src.fetch(Query(src.TABLE, ["value"], entities=["IBGE:TEST"])).empty
