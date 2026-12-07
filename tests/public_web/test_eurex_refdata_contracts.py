from __future__ import annotations

from pathlib import Path

import pytest

from alphaforge.data.public_web.eurex_refdata_contracts import (
    EurexRefdataContractsSource,
)
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_eurex_refdata_contracts_json_parser(tmp_path) -> None:
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures/public_web/eurex_refdata/sample.json"
    )
    source = EurexRefdataContractsSource(api_url=fixture.as_uri(), cache_dir=tmp_path)

    df = source.fetch(
        Query(
            table="eurex.refdata.contracts",
            columns=["product_name", "currency", "expiry_date"],
        )
    )

    assert not df.empty
    assert {"date", "entity_id", "asof_utc", "symbol", "expiry_date"}.issubset(
        df.columns
    )
    assert df["entity_id"].str.endswith(".eurex").all()


def test_eurex_refdata_keeps_contract_without_expiry_field() -> None:
    source = EurexRefdataContractsSource(
        api_url="https://example.com/refdata.json",
        http_client=FakeHttpClient({"refdata.json": b'[{"symbol":"FGBL","ccy":"EUR"}]'}),
    )

    result = source.fetch(Query(table=source.TABLE, columns=[]))

    assert result["entity_id"].tolist() == ["rates.fut.fgbl.unk.eurex"]
    assert result["currency"].tolist() == ["eur"]
    assert result["expiry_date"].isna().all()


@pytest.mark.parametrize("conflicting", [False, True])
def test_eurex_contract_identity_allows_only_exact_duplicates(conflicting: bool) -> None:
    contract = b'{"symbol":"FGBL","expiry_date":"2026-06-10","currency":"EUR"}'
    other = contract.replace(b"2026-06-10", b"2026-06-17") if conflicting else contract
    source = EurexRefdataContractsSource(
        api_url="https://example.com/refdata.json",
        http_client=FakeHttpClient({"refdata.json": b"[" + contract + b"," + other + b"]"}),
    )
    query = Query(table=source.TABLE, columns=[])

    if conflicting:
        with pytest.raises(ValueError, match="conflicting contracts"):
            source.fetch(query)
    else:
        assert source.fetch(query)["entity_id"].tolist() == ["rates.fut.fgbl.202606.eurex"]


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (b'{"data":{"Contracts":{"data":[]}}}', "normalized JSON export"),
        (b'{"errors":[{"message":"Provider failure"}]}', "normalized JSON export"),
        (b'[{"currency":"EUR"}]', "nonempty contract symbols"),
    ],
)
def test_eurex_rejects_unnormalized_exports(payload: bytes, match: str) -> None:
    source = EurexRefdataContractsSource(
        api_url="https://example.com/refdata.json",
        http_client=FakeHttpClient({"refdata.json": payload}),
    )

    with pytest.raises(ValueError, match=match):
        source.fetch(Query(table=source.TABLE, columns=[]))
