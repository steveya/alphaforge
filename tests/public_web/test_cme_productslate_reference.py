from __future__ import annotations

from pathlib import Path

from alphaforge.data.public_web.cme_productslate_reference import CMEProductSlateSource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_cme_productslate_fetch_with_projection_and_entity_filter(tmp_path) -> None:
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures/public_web/cme_productslate/sample.csv"
    )

    source = CMEProductSlateSource(csv_url=fixture.as_uri(), cache_dir=tmp_path)

    all_rows = source.fetch(
        Query(
            table="cme.productslate.reference",
            columns=["product_name", "globex_symbol"],
        )
    )

    assert not all_rows.empty
    assert {"date", "entity_id", "asof_utc", "product_name", "globex_symbol"}.issubset(
        set(all_rows.columns)
    )
    assert all_rows["date"].dt.tz is not None

    entity = all_rows.loc[
        all_rows["product_name"].str.contains("2-Year"), "entity_id"
    ].iloc[0]
    filtered = source.fetch(
        Query(
            table="cme.productslate.reference",
            columns=["product_name"],
            entities=[entity],
        )
    )

    assert filtered["entity_id"].nunique() == 1
    assert filtered["entity_id"].iloc[0] == entity
    assert "product_name" in filtered.columns


def test_cme_productslate_does_not_coerce_numeric_product_identifiers() -> None:
    source = CMEProductSlateSource(http_client=FakeHttpClient({
        "productslate.csv": (
            b"Exchange,Product Code,Product Name,Asset Class,Globex Symbol\n"
            b"CME,001,January Contract,Interest Rates,0001\n"
        ),
    }))

    result = source.fetch(Query(table=source.TABLE, columns=["globex_symbol"]))

    assert result["product_code"].tolist() == ["001"]
    assert result["globex_symbol"].tolist() == ["0001"]
    assert result["entity_id"].tolist() == ["rates.fut.001.cme"]
