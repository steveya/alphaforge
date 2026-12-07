from __future__ import annotations

import json

import pandas as pd

from alphaforge.data.public_web.bea import BEADataSource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_bea_source_fetch() -> None:
    payload = {
        "BEAAPI": {
            "Results": {"Data": [{"TimePeriod": "2020-01", "DataValue": "110.2"}]}
        }
    }
    http = FakeHttpClient({"api/data": json.dumps(payload).encode()})
    src = BEADataSource(
        api_key="k",
        http_client=http,
        registry_entries=[
            {
                "entity_id": "BEA:TEST",
                "params": {
                    "datasetname": "NIPA",
                    "TableName": "T",
                    "LineNumber": "1",
                    "Frequency": "M",
                    "Year": "ALL",
                },
            }
        ],
    )
    df = src.fetch(Query(table="bea_series", columns=["value"], entities=["BEA:TEST"]))
    assert len(df) == 1


def test_bea_nipa_uses_monthly_periods_and_selected_table_line() -> None:
    payload = {
        "BEAAPI": {"Results": {"Data": [
            {"TimePeriod": "2020M02", "LineNumber": "1", "DataValue": "110.2"},
            {"TimePeriod": "2020M02", "LineNumber": "2", "DataValue": "140.2"},
            {"TimePeriod": "2020M13", "LineNumber": "1", "DataValue": "0"},
        ]}}
    }
    src = BEADataSource(
        api_key="k",
        http_client=FakeHttpClient({"api/data": json.dumps(payload).encode()}),
        registry_entries=[{"entity_id": "BEA:TEST", "params": {"LineNumber": "1"}}],
    )
    df = src.fetch(Query(src.TABLE, ["value"], entities=["BEA:TEST"]))
    assert df["date"].tolist() == [pd.Timestamp("2020-02-29", tz="UTC")]
    assert df["value"].tolist() == [110.2]


def test_bea_default_registry_uses_headline_and_core_lines_for_existing_ids() -> None:
    rows = [
        {"TimePeriod": "2020M02", "LineNumber": str(line), "DataValue": str(value)}
        for line, value in [(1, 100), (2, 200), (3, 300), (6, 600)]
    ]
    http = FakeHttpClient({"api/data": json.dumps({"BEAAPI": {"Results": {"Data": rows}}}).encode()})
    src = BEADataSource(api_key="k", http_client=http)
    expected = {
        "BEA:NIPA:T20804:L1:M:PCEPI": 100,
        "BEA:NIPA:T20804:L2:M:PCEPI": 100,
        "BEA:NIPA:T20804:L3:M:COREPCE": 600,
        "BEA:NIPA:T20804:L6:M:COREPCE": 600,
    }
    df = src.fetch(Query(src.TABLE, ["value"], entities=list(expected)))
    assert dict(zip(df["entity_id"], df["value"], strict=True)) == expected
