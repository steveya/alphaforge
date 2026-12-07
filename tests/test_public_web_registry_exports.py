from __future__ import annotations

import pytest

import alphaforge
from alphaforge.data.contracts import UnsupportedOperationError
from alphaforge.data.public_web import EurexRefdataContractsSource, MOFJGBYieldCurveSource
from alphaforge.data.public_web.http import CachedHttpClient
from alphaforge.data.query import Query


def test_root_exports_default_public_web_registry() -> None:
    sources = alphaforge.default_public_web_sources()

    assert "mof_jgb_yields" in sources
    assert "philadelphia_spf" in sources
    assert "cftc_cot_disagg" in sources
    assert isinstance(sources["mof_jgb_yields"], MOFJGBYieldCurveSource)
    assert "mof.jgb.yields" in sources["mof_jgb_yields"].schemas()


def test_root_exports_mof_source_constructor() -> None:
    assert alphaforge.MOFJGBYieldCurveSource is MOFJGBYieldCurveSource


def test_eurex_registry_describes_unconfigured_export_without_attempting_network(monkeypatch) -> None:
    monkeypatch.delenv("EUREX_REFDATA_API_URL", raising=False)

    def unexpected_request(*args, **kwargs):
        pytest.fail("Unconfigured Eurex source attempted an HTTP request")

    monkeypatch.setattr(CachedHttpClient, "get_bytes", unexpected_request)
    source = alphaforge.default_public_web_sources()["eurex_refdata_contracts"]

    assert isinstance(source, EurexRefdataContractsSource)
    assert "eurex.refdata.contracts" in source.schemas()
    with pytest.raises(UnsupportedOperationError, match="EUREX_REFDATA_API_URL"):
        source.fetch(Query("eurex.refdata.contracts", ["symbol"]))


def test_eurex_registry_fetches_the_configured_normalized_export(monkeypatch) -> None:
    export_url = "https://example.com/eurex/contracts.json"
    monkeypatch.setenv("EUREX_REFDATA_API_URL", export_url)

    def fake_export(_client, *, url, **kwargs):
        assert url == export_url
        return b'{"data":[{"symbol":"FGBL","ccy":"EUR","expiry_date":"2026-06-10"}]}'

    monkeypatch.setattr(CachedHttpClient, "get_bytes", fake_export)
    source = alphaforge.default_public_web_sources()["eurex_refdata_contracts"]

    result = source.fetch(Query("eurex.refdata.contracts", ["currency"]))

    assert result["entity_id"].tolist() == ["rates.fut.fgbl.202606.eurex"]
    assert result["currency"].tolist() == ["eur"]
