from __future__ import annotations

from io import BytesIO

import pandas as pd

from alphaforge.data.public_web.bcb_sgs import BCBSGSDataSource
from alphaforge.data.public_web.http import CachedHttpClient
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


def test_bcb_sgs_http_cache_preserves_historical_visibility(tmp_path, monkeypatch) -> None:
    calls = 0

    def download(request, timeout):
        nonlocal calls
        calls += 1
        return BytesIO(b"data,valor\n01/01/2020,4.50\n")

    monkeypatch.setattr("alphaforge.data.public_web.http.urlopen", download)
    source = BCBSGSDataSource(http_client=CachedHttpClient(cache_dir=tmp_path, cache_partition="static"))
    clock = pd.Timestamp.now(tz="UTC")
    monkeypatch.setattr(source, "_now_fn", lambda: clock)

    initial = source.fetch(Query(source.TABLE, ["value"], entities=["432"]))
    cutoff = initial["asof_utc"].iloc[0]
    clock += pd.Timedelta(days=1)
    cached = source.fetch(Query(source.TABLE, ["value"], entities=["432"], asof=cutoff))

    pd.testing.assert_frame_equal(cached, initial)
    assert source.fetch(Query(
        source.TABLE, ["value"], entities=["432"], asof=cutoff - pd.Timedelta(microseconds=1),
    )).empty
    assert calls == 1
