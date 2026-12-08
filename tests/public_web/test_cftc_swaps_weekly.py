from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from alphaforge.data.public_web.cftc_swaps_weekly import CFTCWeeklySwapsSource
from alphaforge.data.public_web.http import CachedHttpClient
from alphaforge.data.query import Query


def test_cftc_swaps_weekly_csv_parse_and_filters(tmp_path) -> None:
    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures/public_web/cftc_swaps/sample.csv"
    )
    source = CFTCWeeklySwapsSource(file_urls=[fixture.as_uri()], cache_dir=tmp_path)

    df = source.fetch(
        Query(
            table="cftc.swaps.weekly",
            columns=["metric", "currency"],
            start=pd.Timestamp("2026-01-01", tz="UTC"),
            end=pd.Timestamp("2026-01-05", tz="UTC"),
        )
    )

    assert not df.empty
    assert {"date", "entity_id", "asof_utc", "value"}.issubset(df.columns)
    assert str(df["date"].dtype).startswith(("datetime64[ns,", "datetime64[us,"))
    assert (df["date"] <= pd.Timestamp("2026-01-05", tz="UTC")).all()


class _ArchiveHttpClient:
    def __init__(self, payloads):
        self.payloads = payloads
        self.calls = []

    def get_bytes(self, *, url, **kwargs):
        self.calls.append(url)
        return self.payloads[url]


@pytest.mark.parametrize(
    ("start", "end", "expected_years"),
    [
        ("2022-01-01", "2024-12-31", [2022, 2023, 2024]),
        ("2023-01-01", None, [2023, 2024, 2025]),
        (None, "2023-12-31", [2021, 2022, 2023]),
        (None, None, [2021, 2022, 2023, 2024, 2025]),
        ("2023-01-01", "2023-12-31", [2023]),
    ],
)
def test_cftc_swaps_discovery_respects_complete_year_bounds(start, end, expected_years):
    archive_url = "https://example.com/index.htm"
    years = range(2021, 2026)
    links = "".join(f'<a href="report_{year}.csv">{year}</a>' for year in years)
    payloads = {archive_url: links.encode()}
    payloads.update(
        {
            f"https://example.com/report_{year}.csv": f"date,value\n{year}-06-01,{year}\n".encode()
            for year in years
        }
    )
    http = _ArchiveHttpClient(payloads)
    source = CFTCWeeklySwapsSource(http_client=http, archive_url=archive_url)

    result = source.fetch(Query(table=source.TABLE, columns=["value"], start=start, end=end))

    assert result["date"].dt.year.tolist() == expected_years
    assert result["value"].tolist() == expected_years
    assert http.calls == [archive_url] + [
        f"https://example.com/report_{year}.csv" for year in expected_years
    ]


def test_cftc_swaps_keeps_undated_archive_links_for_row_filtering():
    archive_url = "https://example.com/index.htm"
    payloads = {
        archive_url: b'<a href="report_2023.csv">2023</a><a href="latest.csv">latest</a>',
        "https://example.com/report_2023.csv": b"date,value\n2023-06-01,1\n",
        "https://example.com/latest.csv": b"date,value\n2023-06-02,2\n2024-06-01,3\n",
    }
    http = _ArchiveHttpClient(payloads)
    source = CFTCWeeklySwapsSource(http_client=http, archive_url=archive_url)

    result = source.fetch(
        Query(table=source.TABLE, columns=["value"], start="2023-01-01", end="2023-12-31")
    )

    assert set(result["value"]) == {1, 2}
    assert result["date"].dt.year.eq(2023).all()
    assert set(http.calls) == set(payloads)


def test_cftc_swaps_reads_all_report_tables_in_zip() -> None:
    archive_url = "https://example.com/reports.zip"
    with io.BytesIO() as archive:
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("first.csv", "week_ending,value\n2026-01-02,11\n")
            zf.writestr("second.csv", "report_date,value\n2026-01-09,12\n")
        http = _ArchiveHttpClient({archive_url: archive.getvalue()})
    source = CFTCWeeklySwapsSource(http_client=http, file_urls=[archive_url])

    result = source.fetch(Query(table=source.TABLE, columns=["report_name"]))

    assert result["value"].tolist() == [11, 12]
    assert result["report_name"].tolist() == ["reports.zip", "reports.zip"]


def test_cftc_swaps_rejects_a_report_with_no_usable_date() -> None:
    report_url = "https://example.com/report.csv"
    http = _ArchiveHttpClient({report_url: b"date,value\nunknown,12\n"})
    source = CFTCWeeklySwapsSource(http_client=http, file_urls=[report_url])

    with pytest.raises(RuntimeError, match="report.csv"):
        source.fetch(Query(table=source.TABLE, columns=[]))


def test_cftc_swaps_uses_release_evidence_separately_from_the_week_end() -> None:
    report_url = "https://example.com/report.csv"
    http = _ArchiveHttpClient({
        report_url: (
            b"week_ending,value,publication_time_utc,release_date\n"
            b"2026-05-01,1,2026-05-18T19:30:00Z,\n"
            b"2026-05-08,2,,2026-05-25\n"
            b"2026-05-15,3,,\n"
        ),
    })
    source = CFTCWeeklySwapsSource(
        http_client=http,
        file_urls=[report_url],
        now_fn=lambda: pd.Timestamp("2026-06-10T15:00:00Z"),
    )

    before_release = source.fetch(Query(table=source.TABLE, columns=[], asof="2026-05-18T18:00:00Z"))
    explicit_release = source.fetch(Query(table=source.TABLE, columns=[], asof="2026-05-18T20:00:00Z"))
    later = source.fetch(Query(table=source.TABLE, columns=[], asof="2026-05-26T04:00:00Z"))
    current = source.fetch(Query(table=source.TABLE, columns=[]))

    assert before_release.empty
    assert explicit_release["value"].tolist() == [1]
    assert explicit_release["date"].tolist() == [pd.Timestamp("2026-05-01", tz="UTC")]
    assert explicit_release["asof_utc"].tolist() == [pd.Timestamp("2026-05-18T19:30:00Z")]
    assert later["value"].tolist() == [1, 2]
    assert current["asof_utc"].iloc[-1] == pd.Timestamp("2026-06-10T15:00:00Z")


def test_cftc_swaps_distinguishes_a_release_date_from_an_explicit_midnight() -> None:
    report_url = "https://example.com/report.csv"
    http = _ArchiveHttpClient({report_url: (
        b"week_ending,release_time_utc,value\n"
        b"2025-12-26,2026-01-07T00:00:00Z,41\n"
        b"2026-01-02,2026-01-07,42\n"
    )})
    source = CFTCWeeklySwapsSource(http_client=http, file_urls=[report_url])

    during_release_day = source.fetch(
        Query(source.TABLE, [], asof="2026-01-07T12:00:00Z")
    )
    after_release_day = source.fetch(
        Query(source.TABLE, [], asof="2026-01-08T05:00:00Z")
    )

    assert during_release_day["value"].tolist() == [41]
    assert after_release_day["value"].tolist() == [41, 42]
    assert after_release_day["asof_utc"].tolist() == list(pd.to_datetime([
        "2026-01-07T00:00:00Z", "2026-01-08T05:00:00Z",
    ]))


def test_cftc_swaps_preserves_report_acquisition_time_and_release_precedence(tmp_path) -> None:
    report = tmp_path / "report.csv"
    report.write_text(
        "week_ending,release_time_utc,value\n"
        "2026-01-02,2026-01-07T18:00:00Z,1\n"
        "2026-01-09,,2\n",
        encoding="utf-8",
    )
    client = CachedHttpClient(cache_dir=tmp_path / "cache", cache_partition="flat")
    source = CFTCWeeklySwapsSource(http_client=client, file_urls=[report.as_uri()])
    first = source.fetch(Query(source.TABLE, []))
    acquired_at = first["asof_utc"].iloc[1]
    report.unlink()
    source._now_fn = lambda: acquired_at + pd.Timedelta(hours=1)

    cached = source.fetch(Query(source.TABLE, [], asof=acquired_at))
    pd.testing.assert_frame_equal(cached, first)
    assert cached["asof_utc"].iloc[0] == pd.Timestamp("2026-01-07T18:00:00Z")


def test_cftc_swaps_archive_page_without_tabular_exports_fails_explicitly() -> None:
    archive_url = "https://example.com/archives"
    http = _ArchiveHttpClient({archive_url: b'<a href="/node/123">2026 Report</a>'})
    source = CFTCWeeklySwapsSource(http_client=http, archive_url=archive_url)

    with pytest.raises(RuntimeError, match="no supported tabular exports"):
        source.fetch(Query(table=source.TABLE, columns=[]))
