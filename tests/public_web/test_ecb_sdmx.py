from __future__ import annotations

import pandas as pd

from alphaforge.data.public_web.ecb_sdmx import ECBSDMXDataSource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_ecb_sdmx_source_fetch() -> None:
    csv = "TIME_PERIOD,OBS_VALUE\n2020-01,104.2\n"
    http = FakeHttpClient({"ICP": csv.encode()})
    src = ECBSDMXDataSource(
        http_client=http,
        registry_entries=[
            {
                "entity_id": "ECB:TEST",
                "flowRef": "ICP",
                "key": "M.U2.N.000000.4.INX",
                "params": {"format": "csvdata"},
            }
        ],
    )
    df = src.fetch(
        Query(table="ecb_sdmx_series", columns=["value"], entities=["ECB:TEST"])
    )
    assert len(df) == 1


def test_ecb_daily_series_pushes_down_exact_daily_bounds() -> None:
    csv = "TIME_PERIOD,OBS_VALUE\n2020-02-02,104.2\n"
    http = FakeHttpClient({"startPeriod=2020-02-02&endPeriod=2020-02-02": csv.encode()})
    src = ECBSDMXDataSource(
        http_client=http,
        registry_entries=[{"entity_id": "ECB:DAILY", "flowRef": "EXR", "key": "D.USD.EUR.SP00.A"}],
    )
    df = src.fetch(Query(src.TABLE, ["value"], entities=["ECB:DAILY"],
                         start="2020-02-02", end="2020-02-02"))
    assert df["date"].tolist() == [pd.Timestamp("2020-02-02", tz="UTC")]
    assert df["value"].tolist() == [104.2]


def test_ecb_quarterly_period_end_and_bad_period() -> None:
    csv = "TIME_PERIOD,OBS_VALUE\n2020-Q1,104.2\n2020-13,105.3\n"
    http = FakeHttpClient({"startPeriod=2020-Q1&endPeriod=2020-Q1": csv.encode()})
    src = ECBSDMXDataSource(
        http_client=http,
        registry_entries=[{"entity_id": "ECB:QUARTERLY", "flowRef": "TEST", "key": "Q.A"}],
    )
    df = src.fetch(Query(src.TABLE, ["value"], entities=["ECB:QUARTERLY"],
                         start="2020-03-31", end="2020-03-31"))
    assert df["date"].tolist() == [pd.Timestamp("2020-03-31", tz="UTC")]
    assert df["value"].tolist() == [104.2]


def test_ecb_registry_keeps_distinct_index_generations() -> None:
    src = ECBSDMXDataSource(http_client=FakeHttpClient({
        "/ICP/M.U2.N.000000.4.INX?": b"TIME_PERIOD,OBS_VALUE\n2025-12,129.54\n",
        "/HICP/M.U2.N.000000.4D0.INX?": b"TIME_PERIOD,OBS_VALUE\n2026-01,101.0\n",
    }))
    entities = ["ECB:HICP:EA:CP00:IDX", "ECB:HICP:EA:CP00:I25"]
    df = src.fetch(Query(src.TABLE, ["value"], entities=entities))
    assert dict(zip(df["entity_id"], df["value"], strict=True)) == dict(
        zip(entities, [129.54, 101.0], strict=True)
    )
