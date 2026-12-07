from __future__ import annotations

import io
import json
import zipfile
from urllib.parse import parse_qs

import pandas as pd
import pytest

from alphaforge.data.public_web.destatis_genesis import DestatisGenesisDataSource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_destatis_source_fetch() -> None:
    payload = {"Object": {"Value": [{"time": "202001", "value": "106.8"}]}}
    http = FakeHttpClient({"61111-0001": json.dumps(payload).encode()})
    src = DestatisGenesisDataSource(
        api_key="k",
        http_client=http,
        registry_entries=[
            {
                "entity_id": "DESTATIS:TEST",
                "table_code": "61111-0001",
                "params": {"name": "data", "format": "json"},
            }
        ],
    )
    df = src.fetch(
        Query(table="destatis_series", columns=["value"], entities=["DESTATIS:TEST"])
    )
    assert len(df) == 1


def test_destatis_preserves_numeric_zero() -> None:
    rows = [
        {"time": "202001", "value": 0, "Wert": "21"},
        {"time": "2020-02", "Wert": "106,8"},
    ]
    http = FakeHttpClient({"61111-0001": json.dumps({"Object": {"Value": rows}}).encode()})
    src = DestatisGenesisDataSource(
        http_client=http,
        registry_entries=[{"entity_id": "DESTATIS:TEST", "table_code": "61111-0001"}],
    )
    df = src.fetch(Query(src.TABLE, ["value"], entities=["DESTATIS:TEST"]))
    assert df["date"].tolist() == list(pd.to_datetime(["2020-01-31", "2020-02-29"], utc=True))
    assert df["value"].tolist() == [0, 106.8]


@pytest.mark.parametrize(
    ("entity", "table", "statistic", "code_column", "month_column"),
    [
        ("DESTATIS:CPI:ALL_ITEMS:IDX", "61111-0002", "61111", "1_variable_code",
         "1_variable_attribute_code"),
        ("DESTATIS:HICP:ALL_ITEMS:IDX", "61121-0002", "61121", "variable_code_1",
         "variable_attribute_code_1"),
    ],
)
def test_destatis_default_uses_authenticated_flatfile_table(
    entity, table, statistic, code_column, month_column,
) -> None:
    csv = (
        f"statistics_code;time;{code_column};{month_column};value;value_unit\n"
        f"{statistic};2025;MONAT;MONAT01;120,3;2020=100\n"
        f"{statistic};2025;MONAT;MONAT01;2,3;Prozent\n"
        f"{statistic};2025;MONAT;MONAT02;120,8;2020 = 100\n"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(f"{table}_de_flat.csv", csv)

    class Client:
        def get_bytes(self, *, url, data, headers, **kwargs):
            assert url == "https://genesis.destatis.de/genesisWS/rest/2020/data/tablefile"
            assert headers == {
                "Content-Type": "application/x-www-form-urlencoded",
                "username": "test-token",
                "password": "",
            }
            assert parse_qs(data.decode()) == {
                "name": [table], "language": ["de"], "format": ["ffcsv"], "compress": ["true"],
                "startyear": ["2025"], "endyear": ["2025"],
            }
            return buffer.getvalue()

    src = DestatisGenesisDataSource(api_key="test-token", http_client=Client())
    df = src.fetch(Query(src.TABLE, ["value"], start="2025-01-31", end="2025-02-28",
                         entities=[entity]))
    assert df["date"].tolist() == list(pd.to_datetime(["2025-01-31", "2025-02-28"], utc=True))
    assert df["value"].tolist() == [120.3, 120.8]
