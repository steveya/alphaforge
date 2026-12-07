from __future__ import annotations

import pandas as pd

from alphaforge.data.public_web.anp_fuel_prices import ANPFuelPricesDataSource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_anp_fuel_source_fetch() -> None:
    html = '<a href="https://example.com/anp.csv">csv</a>'
    csv = "DATA INICIAL,PRODUTO,ESTADO,PRECO MEDIO REVENDA\n2020-01-06,Gasolina Comum,SP,4.39\n"
    http = FakeHttpClient({"landing.html": html.encode(), "anp.csv": csv.encode()})
    src = ANPFuelPricesDataSource(
        http_client=http, landing_url="https://example.com/landing"
    )
    df = src.fetch(Query(table="anp_fuel_prices_weekly", columns=["value"]))
    assert not df.empty


def test_anp_reads_localized_csv_and_does_not_backdate_current_data() -> None:
    html = '<a href="anp.csv?download=1">csv</a>'
    csv = "DATA INICIAL;PRODUTO;ESTADO;PREÇO MÉDIO REVENDA\n02/03/2020;Gasolina Comum;SP;4,39\n"
    http = FakeHttpClient({"landing.html": html.encode(), "anp.csv": csv.encode("cp1252")})
    source = ANPFuelPricesDataSource(
        http_client=http, landing_url="https://example.com/landing"
    )

    result = source.fetch(Query(table=source.TABLE, columns=["product"]))
    historical = source.fetch(
        Query(table=source.TABLE, columns=["product"], asof=pd.Timestamp("2021-01-01"))
    )

    assert result["date"].tolist() == [pd.Timestamp("2020-03-02", tz="UTC")]
    assert result["value"].tolist() == [4.39]
    assert result["entity_id"].tolist() == ["anp_fuel.gasolina_comum.state.sp"]
    assert historical.empty
    assert list(historical.columns) == list(result.columns)
