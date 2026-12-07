from __future__ import annotations

import io
import zipfile

import pandas as pd
import pytest

from alphaforge.data.public_web.b3_historical_quotes import B3HistoricalQuotesDataSource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def _quote_line(year: int) -> str:
    line = [" "] * 220
    line[0:2] = list("01")
    line[2:10] = list(f"{year}0102")
    line[12:24] = list("PETR4       ")
    line[56:69] = list(f"{1234500:013d}")
    line[69:82] = list(f"{1250000:013d}")
    line[82:95] = list(f"{1220000:013d}")
    line[108:121] = list(f"{1240000:013d}")
    line[170:188] = list(f"{1000000:018d}")
    return "".join(line)


def test_b3_quotes_source_fetch() -> None:
    html = '<a href="https://example.com/COTAHIST_A2020.zip">zip</a>'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.TXT", "Read me\n")
        zf.writestr("COTAHIST_A2020.TXT", _quote_line(2020))

    http = FakeHttpClient(
        {"landing.html": html.encode(), "COTAHIST_A2020.zip": buf.getvalue()}
    )
    src = B3HistoricalQuotesDataSource(
        http_client=http, page_url="https://example.com/page"
    )
    df = src.fetch(
        Query(
            table="b3_equity_quotes_daily",
            columns=["close"],
            start=pd.Timestamp("2020-01-01", tz="UTC"),
            end=pd.Timestamp("2020-12-31", tz="UTC"),
        )
    )
    assert not df.empty
    assert {"date", "ticker", "asof_utc", "close"}.issubset(df.columns)
    assert df["volume"].tolist() == [10_000.0]


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2020-01-01", "2022-12-31", [2020, 2021, 2022]),
        ("2020-01-01", None, [2020, 2021, 2022, 2023]),
        (None, "2022-12-31", [2019, 2020, 2021, 2022]),
    ],
)
def test_b3_archive_bounds_keep_interior_and_open_years(start, end, expected) -> None:
    files = {f"COTAHIST_A{year}.TXT": _quote_line(year).encode() for year in range(2019, 2024)}
    links = "".join(f'<a href="{name}">{name}</a>' for name in files)
    source = B3HistoricalQuotesDataSource(
        http_client=FakeHttpClient({"landing.html": links.encode(), **files}),
        page_url="https://example.com/index",
    )

    result = source.fetch(Query(table=source.TABLE, columns=["close"], start=start, end=end))

    assert result["date"].dt.year.tolist() == expected
