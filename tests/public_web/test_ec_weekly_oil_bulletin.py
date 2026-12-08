from __future__ import annotations

import pandas as pd

from alphaforge.data.public_web.ec_weekly_oil_bulletin import (
    ECWeeklyOilBulletinDataSource,
)
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_ec_oil_bulletin_source_fetch(monkeypatch) -> None:
    html = (
        '<a href="https://example.com/with_tax.xlsx">with</a>'
        '<a href="https://example.com/without_tax.xlsx?download=1">without</a>'
    )
    http = FakeHttpClient({
        "bulletin.html": html.encode(),
        "with_tax.xlsx": b"dummy",
        "without_tax.xlsx": b"dummy",
    })
    src = ECWeeklyOilBulletinDataSource(
        http_client=http, bulletin_url="https://example.com/bulletin"
    )

    import alphaforge.data.public_web.ec_weekly_oil_bulletin as mod

    monkeypatch.setattr(
        mod,
        "parse_xlsx_bytes",
        lambda data: pd.DataFrame(
            {
                "date": ["2020-01-06"],
                "product": ["Eurosuper95"],
                "country": ["DE"],
                "price": [1.23],
            }
        ),
    )

    df = src.fetch(Query(table="ec_oil_bulletin_weekly", columns=["tax_flag"]))
    assert set(df["tax_flag"]) == {"WITH_TAX", "NO_TAX"}
    assert df["entity_id"].nunique() == 2


def test_ec_oil_bulletin_uses_each_workbooks_acquisition_clock(monkeypatch) -> None:
    html = b'<a href="with_tax.xlsx">with</a><a href="without_tax.xlsx">without</a>'
    volumes = {"with_tax.xlsx": b"1.23", "without_tax.xlsx": b"2.34"}
    source = ECWeeklyOilBulletinDataSource(
        http_client=FakeHttpClient({"bulletin.html": html, **volumes}),
        bulletin_url="https://example.com/bulletin",
    )
    clocks = {
        "with_tax.xlsx": pd.Timestamp("2026-01-07T12:00:00Z"),
        "without_tax.xlsx": pd.Timestamp("2026-01-08T13:30:00Z"),
    }

    def workbook_response(*, url, source, artifact_name):
        return volumes[artifact_name], clocks[artifact_name]

    monkeypatch.setattr(source, "_get_response", workbook_response, raising=False)
    monkeypatch.setattr(
        "alphaforge.data.public_web.ec_weekly_oil_bulletin.parse_xlsx_bytes",
        lambda data: pd.DataFrame({"price": [float(data)]}),
    )
    query = Query(source.TABLE, ["tax_flag"], asof=clocks["without_tax.xlsx"])

    result = source.fetch(query).sort_values("asof_utc")

    assert result["tax_flag"].tolist() == ["WITH_TAX", "NO_TAX"]
    assert result["asof_utc"].tolist() == list(clocks.values())
    assert result["date"].tolist() == [clock.normalize() for clock in clocks.values()]
