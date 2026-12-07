from __future__ import annotations

import pandas as pd

from alphaforge.data.public_web.bcb_sgs import BCBSGSDataSource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_bcb_sgs_source_fetch() -> None:
    csv = "data,valor\n01/01/2020,4.50\n"
    http = FakeHttpClient({"bcdata.sgs.432": csv.encode()})
    src = BCBSGSDataSource(http_client=http)
    df = src.fetch(Query(table="bcb_sgs_series", columns=["value"], entities=["432"]))
    assert len(df) == 1


def test_bcb_sgs_parses_decimal_commas_and_valid_dates() -> None:
    csv = '"data";"valor"\n"01/02/2020";"4,50"\n"--";"1,23"\n'
    src = BCBSGSDataSource(http_client=FakeHttpClient({"bcdata.sgs.432": csv.encode()}))
    df = src.fetch(Query(src.TABLE, ["value"], entities=["432"]))
    assert df["date"].tolist() == [pd.Timestamp("2020-02-01", tz="UTC")]
    assert df["value"].tolist() == [4.50]
