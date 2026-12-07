from __future__ import annotations

from pathlib import Path

from alphaforge.data.public_web.lch_cdsclear_daily import LCHCDSClearDailySource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_lch_cdsclear_daily_html_parser(tmp_path) -> None:
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures/public_web/lch_cdsclear/sample.html"
    )
    source = LCHCDSClearDailySource(volumes_url=fixture.as_uri(), cache_dir=tmp_path)

    df = source.fetch(
        Query(
            table="lch.cdsclear.daily",
            columns=["metric", "segment"],
        )
    )

    assert not df.empty
    assert {"date", "entity_id", "asof_utc", "value"}.issubset(df.columns)
    assert df["entity_id"].str.contains("lch").all()


def test_lch_infers_metric_from_the_actual_value_column() -> None:
    html = (
        b"<table><tr><th>Date</th><th>Segment</th><th>Trades</th></tr>"
        b"<tr><td>2026-01-02</td><td>CDX</td><td>321</td></tr></table>"
    )
    source = LCHCDSClearDailySource(
        volumes_url="https://example.com/stats.html",
        http_client=FakeHttpClient({"stats.html": html}),
    )

    result = source.fetch(Query(table=source.TABLE, columns=["metric"]))

    assert result["value"].tolist() == [321]
    assert result["metric"].tolist() == ["trades"]
    assert result["entity_id"].tolist() == ["credit.cds.cdx.trades.lch"]


def test_lch_recovers_td_header_without_optional_html_parser(monkeypatch) -> None:
    def missing_parser(*args, **kwargs):
        raise ImportError("Optional HTML parser is unavailable")

    monkeypatch.setattr("alphaforge.data.public_web.parsing.pd.read_html", missing_parser)
    html = (
        b"<table><tr><td>Date</td><td>Volume</td></tr>"
        b"<tr><td>2026-02-02</td><td>1000</td></tr></table>"
    )
    source = LCHCDSClearDailySource(
        volumes_url="https://example.com/stats.html",
        http_client=FakeHttpClient({"stats.html": html}),
    )

    result = source.fetch(Query(source.TABLE, ["metric"]))

    assert result["value"].tolist() == [1000]
    assert result["metric"].tolist() == ["volume"]
