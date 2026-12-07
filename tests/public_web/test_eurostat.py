from __future__ import annotations

import json

import pandas as pd
import pytest

from alphaforge.data.public_web.eurostat import EurostatDataSource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_eurostat_source_fetch() -> None:
    payload = {
        "value": {"0": 105.1},
        "dimension": {"time": {"category": {"label": {"0": "2020-01"}}}},
    }
    http = FakeHttpClient({"prc_hicp_midx": json.dumps(payload).encode()})
    src = EurostatDataSource(
        http_client=http,
        registry_entries=[
            {"entity_id": "EUROSTAT:TEST", "dataset": "prc_hicp_midx", "filters": {}}
        ],
    )
    df = src.fetch(
        Query(table="eurostat_series", columns=["value"], entities=["EUROSTAT:TEST"])
    )
    assert len(df) == 1


@pytest.mark.parametrize("values", [{"1": 105.1, "2": 105.3}, [None, 105.1, 105.3]])
def test_eurostat_json_stat_uses_category_positions(values) -> None:
    payload = {
        "id": ["freq", "time", "geo"],
        "size": [1, 3, 1],
        "value": values,
        "dimension": {"time": {"category": {
            "index": {"2020-03": 2, "2020-01": 0, "2020-02": 1},
            "label": {"2020-03": "March 2020", "2020-01": "January 2020", "2020-02": "February 2020"},
        }}},
    }
    src = EurostatDataSource(
        http_client=FakeHttpClient({"prc_hicp_midx": json.dumps(payload).encode()}),
        registry_entries=[{"entity_id": "EUROSTAT:TEST", "dataset": "prc_hicp_midx"}],
    )
    df = src.fetch(Query(src.TABLE, ["value"], entities=["EUROSTAT:TEST"]))
    assert df["date"].tolist() == list(pd.to_datetime(["2020-02-29", "2020-03-31"], utc=True))
    assert df["value"].tolist() == [105.1, 105.3]


def test_eurostat_rejects_multiple_series_per_registry_entity() -> None:
    payload = {
        "id": ["time", "geo"], "size": [1, 2], "value": {"0": 1.0, "1": 2.0},
        "dimension": {"time": {"category": {"index": ["2020-02"]}}},
    }
    src = EurostatDataSource(http_client=FakeHttpClient({
        "prc_hicp_midx": json.dumps(payload).encode(),
    }))
    with pytest.raises(ValueError, match="one series"):
        src.fetch(Query(src.TABLE, ["value"], entities=["EUROSTAT:HICP:EA:CP00:IDX"]))


def test_eurostat_registry_keeps_distinct_index_generations() -> None:
    def payload(period, value):
        return json.dumps({
            "id": ["time"], "size": [1], "value": {"0": value},
            "dimension": {"time": {"category": {"index": [period]}}},
        }).encode()

    src = EurostatDataSource(http_client=FakeHttpClient({
        "prc_hicp_midx?geo=EA20&coicop=CP00&unit=I15&freq=M": payload("2025-12", 129.54),
        "prc_hicp_minr?geo=EA&coicop18=TOTAL&unit=I25&freq=M": payload("2026-01", 101.0),
        "prc_hicp_minr?geo=DE&coicop18=TOTAL&unit=I25&freq=M": payload("2026-01", 102.0),
    }))
    expected = {
        "EUROSTAT:HICP:EA:CP00:IDX": 129.54,
        "EUROSTAT:HICP:EA:TOTAL:I25": 101.0,
        "EUROSTAT:HICP:DE:TOTAL:I25": 102.0,
    }
    df = src.fetch(Query(src.TABLE, ["value"], entities=list(expected)))
    assert dict(zip(df["entity_id"], df["value"], strict=True)) == expected
