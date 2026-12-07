from __future__ import annotations

from pathlib import Path

from alphaforge.data.public_web.eurex_stats_daily import EurexStatsDailySource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_eurex_stats_daily_html_parser(tmp_path) -> None:
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures/public_web/eurex_market_stats/sample.html"
    )
    source = EurexStatsDailySource(stats_url=fixture.as_uri(), cache_dir=tmp_path)

    df = source.fetch(
        Query(
            table="eurex.stats.daily",
            columns=["product_group", "product_name"],
        )
    )

    assert not df.empty
    assert {"date", "entity_id", "asof_utc", "volume", "open_interest"}.issubset(
        df.columns
    )
    assert df["entity_id"].str.startswith("eurex.").all()


def test_eurex_stats_matches_supported_openinterest_alias_in_table_selection() -> None:
    html = (
        b"<table><tr><th>Date</th><th>Product</th><th>OpenInterest</th></tr>"
        b"<tr><td>2026-01-02</td><td>Bund</td><td>321</td></tr></table>"
    )
    source = EurexStatsDailySource(
        stats_url="https://example.com/stats.html",
        http_client=FakeHttpClient({"stats.html": html}),
    )

    result = source.fetch(Query(table=source.TABLE, columns=[]))

    assert result["open_interest"].tolist() == [321]
