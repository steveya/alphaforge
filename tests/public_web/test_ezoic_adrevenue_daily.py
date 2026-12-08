from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from alphaforge.data.public_web.ezoic_adrevenue_daily import EzoicAdRevenueDailySource
from alphaforge.data.public_web.http import CachedHttpClient
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_ezoic_adrevenue_daily_json_parser_and_entity_filter(tmp_path) -> None:
    fixture = (
        Path(__file__).resolve().parents[1] / "fixtures/public_web/ezoic/sample.json"
    )
    source = EzoicAdRevenueDailySource(data_url=fixture.as_uri(), cache_dir=tmp_path)

    all_rows = source.fetch(
        Query(
            table="ezoic.adrevenue.daily",
            columns=["region"],
            start=pd.Timestamp("2026-01-01", tz="UTC"),
            end=pd.Timestamp("2026-01-01", tz="UTC"),
        )
    )

    assert not all_rows.empty
    assert {"date", "entity_id", "asof_utc", "value"}.issubset(all_rows.columns)

    entity = all_rows["entity_id"].iloc[0]
    filtered = source.fetch(
        Query(
            table="ezoic.adrevenue.daily",
            columns=["value"],
            entities=[entity],
        )
    )
    assert filtered["entity_id"].nunique() == 1


def test_ezoic_reads_embedded_json_and_coalesces_record_aliases() -> None:
    html = (
        b'<script>window.__INITIAL_DATA__ = {"note":"ends in };", "series":['
        b'{"date":"2026-01-02","value":101},{"day":"2026-01-03","index":102}]} ;</script>'
    )
    source = EzoicAdRevenueDailySource(
        page_url="https://example.com/index.html",
        http_client=FakeHttpClient({"index.html": html}),
    )

    result = source.fetch(Query(table=source.TABLE, columns=[]))

    assert result["date"].tolist() == list(pd.to_datetime(["2026-01-02", "2026-01-03"], utc=True))
    assert result["value"].tolist() == [101, 102]


@pytest.mark.parametrize("url_type", ["data_url", "page_url"])
def test_ezoic_cache_hit_preserves_original_cutoff(tmp_path, url_type) -> None:
    export = tmp_path / "export"
    payload = b'[{"date":"2026-01-02","value":101}]'
    if url_type == "page_url":
        payload = b"<script>window.__INITIAL_DATA__ = " + payload + b";</script>"
    export.write_bytes(payload)
    client = CachedHttpClient(cache_dir=tmp_path / "cache", cache_partition="flat")
    source = EzoicAdRevenueDailySource(http_client=client, **{url_type: export.as_uri()})

    first = source.fetch(Query(source.TABLE, []))
    acquired_at = first["asof_utc"].iloc[0]
    manifest = source.get_cached_manifest()
    assert manifest.payload_sha256 == sha256(payload).hexdigest()
    assert manifest.acquired_at_utc == acquired_at.isoformat()
    assert manifest.payload_kind == "http_response"
    assert manifest.retention == "replaceable_cache"
    assert manifest.result_kind == "snapshot"
    assert manifest.availability_basis == "snapshot"
    assert manifest.availability_precision == "timestamp"
    assert manifest.observed_entities == tuple(first["entity_id"])
    export.unlink()
    source._now_fn = lambda: acquired_at + pd.Timedelta(hours=1)

    cached = source.fetch(Query(source.TABLE, [], asof=acquired_at))
    pd.testing.assert_frame_equal(cached, first)
    assert source.get_cached_manifest() == manifest
    assert source.fetch(
        Query(source.TABLE, [], asof=acquired_at - pd.Timedelta(microseconds=1))
    ).empty


@pytest.mark.parametrize("conflicting", [False, True])
def test_ezoic_region_identity_allows_only_exact_duplicates(conflicting: bool) -> None:
    duplicate = b'{"date":"2026-01-02","value":101,"region":"global","category":"all"}'
    other = duplicate.replace(b'"all"', b'"retail"') if conflicting else duplicate
    source = EzoicAdRevenueDailySource(
        data_url="https://example.com/data.json",
        http_client=FakeHttpClient({"data.json": b"[" + duplicate + b"," + other + b"]"}),
    )
    query = Query(table=source.TABLE, columns=[])

    if conflicting:
        with pytest.raises(ValueError, match="conflicting records"):
            source.fetch(query)
    else:
        assert source.fetch(query)["value"].tolist() == [101]


def test_ezoic_manifest_separates_http_acquisitions_from_equal_content(tmp_path, monkeypatch):
    url = "https://example.com/data.json?token=credential-secret"
    cache_dir = tmp_path / "not-created"
    client = CachedHttpClient(cache_dir=cache_dir, cache_partition="flat")
    source = EzoicAdRevenueDailySource(http_client=client, data_url=url)
    assert source.get_cached_manifest() is None
    assert not cache_dir.exists()
    payload = b'[{"date":"2026-01-02","value":101}]'
    monkeypatch.setattr(client, "_download_with_retry", lambda *_args, **_kwargs: payload)

    query = Query(source.TABLE, [], start=pd.Timestamp("2026-02-01"))
    frame, first = source.fetch_with_manifest(query)
    assert frame.empty and first.row_count == 1
    assert first.requested_start is None
    assert "credential-secret" not in first.to_json()
    assert source.get_cached_manifest() == first

    client.get_response(url=url, source=source.name, artifact_name="data.json", force=True)
    _, same = source.fetch_with_manifest(query)
    assert same.acquisition_id != first.acquisition_id
    assert same.payload_sha256 == first.payload_sha256

    payload = b'[{"date":"2026-01-02","value":102}]'
    client.get_response(url=url, source=source.name, artifact_name="data.json", force=True)
    _, changed = source.fetch_with_manifest(query)
    assert changed.acquisition_id != same.acquisition_id
    assert changed.payload_sha256 != same.payload_sha256
