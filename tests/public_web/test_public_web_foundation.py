from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from urllib.request import HTTPRedirectHandler
from zipfile import ZipFile

import pandas as pd
import pytest

from alphaforge.data.public_web.archive import (
    ArchiveFetchPlanEntry,
    discover_archive_fetches,
    discover_archive_links,
    filter_urls_for_years,
    iter_yearly_archive_fetches,
    iter_yearly_archive_urls,
)
from alphaforge.data.public_web.base import PublicWebSourceBase
from alphaforge.data.public_web.finalize import (
    empty_frame_for_schema,
    finalize_public_frame,
)
from alphaforge.data.public_web.http import CachedHttpClient
from alphaforge.data.public_web.parsing import (
    parse_html_tables,
    parse_xlsx_bytes,
    parse_zip_csv_bytes,
)
from alphaforge.data.public_web.registry_api import RegistryApiSourceBase
from alphaforge.data.public_web.registry_loader import map_registry
from alphaforge.data.public_web.schema_helpers import (
    event_table_schema,
    single_value_schema,
)
from alphaforge.data.public_web.tabular import (
    artifact_name_from_url,
    candidate_tables,
    resolved_date_series,
    resolved_text_series,
)
from alphaforge.data.public_web.utils import (
    coalesce_columns,
    ensure_date_utc,
    ensure_utc,
    normalize_ccy,
)
from alphaforge.data.query import Query


class _DummySource(PublicWebSourceBase):
    name = "dummy"
    TABLE = "dummy_series"

    def schemas(self):
        return {self.TABLE: single_value_schema(self.TABLE)}


class _DummyRegistrySource(RegistryApiSourceBase):
    name = "dummy_registry"
    TABLE = "dummy_registry_series"

    def __init__(self, *, registry_entries=None) -> None:
        super().__init__(http_client=None)
        self._init_registry(
            "dummy_registry.yaml",
            registry_entries=registry_entries,
            registry_path=None,
        )

    def schemas(self):
        return {self.TABLE: single_value_schema(self.TABLE)}


def test_empty_frame_for_schema_uses_schema_columns() -> None:
    schema = single_value_schema("dummy_series")

    out = empty_frame_for_schema(schema)

    assert list(out.columns) == ["date", "entity_id", "asof_utc", "value"]
    assert out.empty


def test_event_table_schema_preserves_event_metadata() -> None:
    schema = event_table_schema(
        "dummy.events",
        required_columns=["value"],
        native_freq="D",
        time_semantics="point",
        expected_cadence_days=1,
    )

    assert schema.time_column == "ts_utc"
    assert schema.event_time_column == "ts_utc"
    assert schema.native_freq == "D"
    assert schema.time_semantics == "point"
    assert schema.expected_cadence_days == 1


def test_finalize_public_frame_filters_projects_and_sorts() -> None:
    schema = single_value_schema("dummy_series")
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-02-29", "2020-01-31"], utc=True),
            "entity_id": ["series_b", "series_a"],
            "asof_utc": pd.to_datetime(["2020-03-02", "2020-03-01"], utc=True),
            "value": [2.0, 1.0],
            "ignored": [9, 8],
        }
    )

    out = finalize_public_frame(
        frame,
        q=Query(
            table="dummy_series",
            columns=["value"],
            start=pd.Timestamp("2020-01-01"),
            end=pd.Timestamp("2020-12-31"),
            entities=["series_a", "series_b"],
            asof=pd.Timestamp("2020-03-02"),
        ),
        schema=schema,
    )

    assert list(out.columns) == ["date", "entity_id", "asof_utc", "value"]
    assert out["entity_id"].tolist() == ["series_a", "series_b"]
    assert out["value"].tolist() == [1.0, 2.0]


def test_public_web_source_base_builds_schema_empty_frame_from_records() -> None:
    src = _DummySource()
    schema = src.schemas()[src.TABLE]

    out = src._frame_from_records([], schema=schema)

    assert list(out.columns) == ["date", "entity_id", "asof_utc", "value"]
    assert out.empty


def test_registry_api_source_iter_entity_configs_requires_entities() -> None:
    src = _DummyRegistrySource(registry_entries=[{"entity_id": "TEST", "foo": "bar"}])

    with pytest.raises(ValueError, match="requires entities"):
        list(
            src._iter_entity_configs(
                Query(table=src.TABLE, columns=["value"]),
                error_message="dummy registry requires entities",
            )
        )


def test_registry_api_source_iter_entity_configs_skips_unknown_entities() -> None:
    src = _DummyRegistrySource(registry_entries=[{"entity_id": "TEST", "foo": "bar"}])

    pairs = list(
        src._iter_entity_configs(
            Query(table=src.TABLE, columns=["value"], entities=["TEST", "MISSING", "TEST"]),
            error_message="dummy registry requires entities",
        )
    )

    assert len(pairs) == 1
    assert pairs[0][0] == "TEST"
    assert pairs[0][1]["foo"] == "bar"
    assert list(src._iter_entity_configs(
        Query(src.TABLE, ["value"], entities=[]), error_message="entities required"
    )) == []


def test_registry_rejects_duplicate_identities():
    with pytest.raises(ValueError, match="Duplicate registry entity_id"):
        map_registry([{"entity_id": "TEST", "key": "a"}, {"entity_id": "TEST", "key": "b"}])


def test_tabular_candidate_tables_filters_by_any_and_all_columns() -> None:
    matching = pd.DataFrame({"volume": [1], "date": ["2020-01-01"]})
    missing = pd.DataFrame({"price": [1]})

    out = candidate_tables(
        [matching, missing],
        any_of=["volume", "open_interest"],
        all_of=["date"],
    )

    assert out == [matching]


def test_tabular_resolved_helpers_apply_defaults_and_normalization() -> None:
    frame = pd.DataFrame({"trading_day": ["2020-01-02"], "group": ["Equity Index"]})

    dates = resolved_date_series(
        frame,
        ["date", "trading_day"],
        default_date=pd.Timestamp("2020-01-01", tz="UTC"),
    )
    groups = resolved_text_series(
        frame,
        ["product_group", "group"],
        default="unknown",
        case="lower",
        space_replacement="_",
    )

    assert str(dates.iloc[0]) == "2020-01-02 00:00:00+00:00"
    assert groups.iloc[0] == "equity_index"


def test_tabular_timestamps_allow_mixed_provider_formats_and_offsets() -> None:
    values = pd.Series(["2024-01-01T10:30:00Z", "01/02/2024", "2024-01-02T23:30:00-05:00"])
    assert ensure_utc(values).tolist() == [
        pd.Timestamp("2024-01-01T10:30Z"), pd.Timestamp("2024-01-02T00:00Z"),
        pd.Timestamp("2024-01-03T04:30Z"),
    ]
    assert ensure_date_utc(values).tolist() == [
        pd.Timestamp("2024-01-01T00:00Z"), pd.Timestamp("2024-01-02T00:00Z"),
        pd.Timestamp("2024-01-03T00:00Z"),
    ]


def test_column_aliases_are_coalesced_per_row() -> None:
    frame = pd.DataFrame({"price": [0.0, None], "fixed_rate": [5.0, 6.0]})
    assert coalesce_columns(frame, ["price", "fixed_rate"]).tolist() == [0.0, 6.0]
    assert pd.Series(["USD", float("nan")]).map(normalize_ccy).fillna("unk").tolist() == ["usd", "unk"]


def test_current_artifact_cannot_acquire_historical_availability_from_query() -> None:
    source = _DummySource(now_fn=lambda: pd.Timestamp("2025-01-03T14:00Z"))
    query = Query(source.TABLE, ["value"], asof="2025-01-02")
    frame = pd.DataFrame({"date": [pd.Timestamp("2025-01-01T00:00Z")], "entity_id": ["A"],
                          "asof_utc": source._asof_utc(query), "value": [1.0]})
    assert source._finalize(frame, q=query, schema=source.schemas()[source.TABLE]).empty


def test_http_extends_query_and_isolates_request_body_and_headers(tmp_path, monkeypatch):
    requests = []

    def download(request, timeout):
        requests.append(request)
        return BytesIO(str(len(requests)).encode())

    monkeypatch.setattr("alphaforge.data.public_web.http.urlopen", download)
    client = CachedHttpClient(cache_dir=tmp_path, cache_partition="static")
    args = {"source": "example", "artifact_name": "response.json",
            "url": "https://example.org/table?format=json#details", "params": {"year": "2025"}}
    assert client.get_bytes(**args) == client.get_bytes(**args) == b"1"
    assert parse_qs(urlsplit(requests[0].full_url).query) == {"format": ["json"], "year": ["2025"]}
    assert not urlsplit(requests[0].full_url).fragment
    assert client.get_bytes(**args, data=b"one", headers={"username": "alice"}) == b"2"
    assert client.get_bytes(**args, data=b"two", headers={"username": "alice"}) == b"3"
    assert client.get_bytes(**args, data=b"one", headers={"username": "bob"}) == b"4"
    assert client.get_bytes(**args, data=b"one", headers={"username": "alice"}) == b"2"
    assert requests[1].get_method() == "POST"
    entries = [path for path in (tmp_path / "example").rglob("*") if path.is_file()]
    assert len(entries) == 4
    for path in entries:
        with path.open("rb") as handle:
            assert set(json.loads(handle.readline())) == {"retrieved_at", "sha256", "acquisition_id"}


def test_http_does_not_forward_credentials_on_redirect(tmp_path, monkeypatch):
    def download(request, timeout):
        assert request.get_header("Username") == "test-user"
        assert request.get_header("Password") == "test-password"
        redirected = HTTPRedirectHandler().redirect_request(
            request, None, 302, "Found", {}, "https://other.example.org/resource"
        )
        assert redirected is not None
        assert not redirected.has_header("Username")
        assert not redirected.has_header("Password")
        assert redirected.get_header("Accept") == "text/csv"
        return BytesIO(b"response")

    monkeypatch.setattr("alphaforge.data.public_web.http.urlopen", download)
    client = CachedHttpClient(cache_dir=tmp_path, retries=1)
    assert client.get_bytes(
        url="https://example.org/table",
        source="example",
        artifact_name="table.csv",
        data=b"table=sample",
        headers={"username": "test-user", "password": "test-password", "Accept": "text/csv"},
    ) == b"response"


def test_http_receipt_survives_cache_reuse_and_identical_refresh(tmp_path, monkeypatch):
    from alphaforge.data.public_web import http

    now = datetime(2025, 1, 31, 23, 59, tzinfo=timezone.utc)
    first_completion = datetime(2025, 1, 31, 23, 59, 10, tzinfo=timezone.utc)
    bucket = 1
    calls = []
    monkeypatch.setattr(http, "time", SimpleNamespace(
        time=lambda: now.timestamp(),
        gmtime=lambda: SimpleNamespace(tm_year=2025, tm_mon=bucket),
    ))

    def download(request, timeout):
        nonlocal now
        calls.append(request)
        if len(calls) == 1:
            now = first_completion
        return BytesIO(b"same bytes")

    monkeypatch.setattr(http, "urlopen", download)
    args = {"url": "https://example.org/export", "source": "example", "artifact_name": "data.csv"}
    client = CachedHttpClient(cache_dir=tmp_path)
    first = client.get_response(**args)
    assert first.retrieved_at == first_completion
    assert first.sha256 == hashlib.sha256(b"same bytes").hexdigest()

    # A different reader and process clock should observe the same acquisition.
    now = datetime(2025, 2, 1, tzinfo=timezone.utc)
    reader = CachedHttpClient(cache_dir=tmp_path)
    assert reader.get_response(**args) == first
    assert reader.get_bytes(**args) == b"same bytes"
    assert len(calls) == 1

    refreshed = reader.get_response(**args, force=True)
    assert refreshed.retrieved_at == now
    assert refreshed.acquisition_id != first.acquisition_id
    assert refreshed.sha256 == first.sha256
    assert reader.get_response(**args) == refreshed

    bucket = 2
    rollover = reader.get_response(**args)
    assert rollover.acquisition_id not in {first.acquisition_id, refreshed.acquisition_id}
    assert rollover.retrieved_at == now
    assert len(calls) == 3


def test_http_cache_keeps_previous_receipt_during_interrupted_refresh(tmp_path, monkeypatch):
    from alphaforge.data.public_web import http

    responses = iter([b"old", b"new", b"new"])
    monkeypatch.setattr(http, "urlopen", lambda request, timeout: BytesIO(next(responses)))
    args = {"url": "https://example.org/export", "source": "example", "artifact_name": "data.csv"}
    writer = CachedHttpClient(cache_dir=tmp_path, cache_partition="static")
    reader = CachedHttpClient(cache_dir=tmp_path, cache_partition="static")
    first = writer.get_response(**args)
    replace_file = Path.replace
    interrupted = True

    def replace_response(path, destination):
        assert reader.get_response(**args) == first
        if interrupted:
            raise OSError("interrupted publication")
        return replace_file(path, destination)

    monkeypatch.setattr(Path, "replace", replace_response)
    with pytest.raises(OSError, match="interrupted publication"):
        writer.get_response(**args, force=True)
    assert reader.get_response(**args) == first
    assert len([path for path in tmp_path.rglob("*") if path.is_file()]) == 1

    interrupted = False
    fresh = writer.get_response(**args, force=True)
    assert fresh.payload == b"new"
    assert fresh.sha256 != first.sha256
    assert reader.get_response(**args) == fresh


def test_http_does_not_trust_legacy_or_corrupt_acquisition_metadata(tmp_path, monkeypatch):
    from alphaforge.data.public_web import http

    url = "https://example.org/export"
    request_hash = hashlib.sha256(f"{url}?".encode()).hexdigest()[:12]
    old_path = tmp_path / "example" / f"{request_hash}_data.csv"
    old_path.parent.mkdir()
    old_path.write_bytes(b"legacy")
    old_path.with_suffix(".csv.json").write_text(json.dumps({"cached_at_epoch": 100}))

    responses = iter([b"current", b"replacement"])
    monkeypatch.setattr(http, "urlopen", lambda request, timeout: BytesIO(next(responses)))
    args = {"url": url, "source": "example", "artifact_name": "data.csv"}
    client = CachedHttpClient(cache_dir=tmp_path, cache_partition="static")
    first = client.get_response(**args)
    assert first.payload == b"current"
    assert first.retrieved_at.timestamp() > 100

    entry = client._cache_path(**args)
    entry.write_bytes(entry.read_bytes() + b"corrupt")
    recovered = client.get_response(**args)
    assert recovered.payload == b"replacement"
    assert recovered.acquisition_id != first.acquisition_id
    assert old_path.read_bytes() == b"legacy"


def test_public_web_get_response_preserves_custom_bytes_reader(monkeypatch):
    class LegacyClient(CachedHttpClient):
        def get_bytes(self, **kwargs):
            return b"custom response"

    from alphaforge.data.public_web import http

    def unexpected_request(*args, **kwargs):
        pytest.fail("The overridden client must perform the read")

    monkeypatch.setattr(http, "urlopen", unexpected_request)
    now = pd.Timestamp("2025-01-03T14:00Z")
    source = _DummySource(http_client=LegacyClient(), now_fn=lambda: now)
    assert source._get_response(
        url="https://example.org/export", source="example", artifact_name="data.csv",
    ) == (b"custom response", now)


def test_public_web_get_response_uses_an_explicit_custom_receipt():
    class CustomClient:
        def get_bytes(self, **kwargs):
            pytest.fail("An explicit receipt is available")

        def get_response(self, **kwargs):
            return SimpleNamespace(
                payload=b"custom response",
                retrieved_at=datetime.fromisoformat("2025-01-03T22:00:00-05:00"),
            )

    source = _DummySource(http_client=CustomClient())
    payload, retrieved_at = source._get_response(
        url="https://example.org/export", source="example", artifact_name="data.csv",
    )
    assert payload == b"custom response"
    assert retrieved_at.normalize() == pd.Timestamp("2025-01-04", tz="UTC")


def test_public_web_get_response_rejects_custom_receipt_without_timezone():
    class CustomClient(CachedHttpClient):
        def get_response(self, **kwargs):
            return SimpleNamespace(payload=b"unverified time", retrieved_at=datetime(2025, 1, 3))

    source = _DummySource(http_client=CustomClient())
    with pytest.raises(ValueError, match="timezone-aware retrieval time"):
        source._get_response(
            url="https://example.org/export", source="example", artifact_name="data.csv",
        )


def test_xlsx_sheet_selection_accepts_generators():
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name in ("exclude", "first", "second"):
            pd.DataFrame({"Value": [name]}).to_excel(writer, sheet_name=name, index=False)
    result = parse_xlsx_bytes(buffer.getvalue(), sheet_names=(name for name in ["first", "second"]))
    assert result["value"].tolist() == result["_sheet_name"].tolist() == ["first", "second"]


def test_zip_csv_members_with_same_name_preserve_distinct_rows():
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("table.csv", "value\n1\n")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("table.csv", "value\n2\n")
    assert parse_zip_csv_bytes(buffer.getvalue())["value"].tolist() == [1, 2]


def test_html_fallback_keeps_first_body_row_when_there_is_no_header(monkeypatch):
    def unavailable(*args, **kwargs):
        raise ImportError("Optional HTML parser missing")

    monkeypatch.setattr(pd, "read_html", unavailable)
    html = "<table><tr><td>2024-01-01</td><td>20</td></tr><tr><td>2024-01-02</td><td>30</td></tr></table>"
    assert parse_html_tables(html)[0].to_numpy().tolist() == [["2024-01-01", "20"], ["2024-01-02", "30"]]


def test_tabular_artifact_name_from_url_strips_query_string() -> None:
    assert artifact_name_from_url("https://example.com/path/data.csv?x=1", "fallback") == "data.csv"


def test_archive_helpers_discover_filter_and_plan_urls() -> None:
    html = (
        '<a href="/files/report_2020.zip?download=1">a</a>'
        '<a href="/files/report_2021.zip">b</a>'
    )
    links = discover_archive_links(
        html,
        base_url="https://example.com/archive/index.html",
        suffixes=[".zip"],
    )

    filtered = filter_urls_for_years(links, [2021])
    planned = discover_archive_fetches(
        html,
        base_url="https://example.com/archive/index.html",
        suffixes=[".zip"],
        years=[2021],
    )
    yearly = iter_yearly_archive_urls(
        start_year=2009,
        end_year=2012,
        url_template="https://example.com/data_{year}.zip",
        first_year=2006,
        yearly_first_year=2010,
        historical_url="https://example.com/historical.zip",
        historical_last_year=2011,
    )
    yearly_planned = iter_yearly_archive_fetches(
        start_year=2009,
        end_year=2012,
        url_template="https://example.com/data_{year}.zip",
        first_year=2006,
        yearly_first_year=2010,
        historical_url="https://example.com/historical.zip",
        historical_last_year=2011,
    )

    assert links == [
        "https://example.com/files/report_2020.zip?download=1",
        "https://example.com/files/report_2021.zip",
    ]
    assert filtered == ["https://example.com/files/report_2021.zip"]
    assert planned == [
        ArchiveFetchPlanEntry(
            url="https://example.com/files/report_2021.zip",
            artifact_name="report_2021.zip",
            year=2021,
        )
    ]
    assert yearly == [
        "https://example.com/historical.zip",
        "https://example.com/data_2012.zip",
    ]
    assert yearly_planned == [
        ArchiveFetchPlanEntry(
            url="https://example.com/historical.zip",
            artifact_name="historical.zip",
            year=None,
        ),
        ArchiveFetchPlanEntry(
            url="https://example.com/data_2012.zip",
            artifact_name="data_2012.zip",
            year=2012,
        ),
    ]
