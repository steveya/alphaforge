from __future__ import annotations

import io

import pandas as pd

from alphaforge.data.public_web.philadelphia_spf import PhiladelphiaSPFMeanLevelSource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def _sample_workbook_bytes(sheet: pd.DataFrame | None = None) -> bytes:
    if sheet is None:
        sheet = pd.DataFrame(
            {
                "YEAR": [2020, 2020],
                "QUARTER": [1, 2],
                "TBILL": [1.25, 1.10],
                "TBOND10Y": [2.05, 1.90],
            }
        )
    with io.BytesIO() as buffer:
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            sheet.to_excel(writer, sheet_name="Mean Level", index=False)
        return buffer.getvalue()


def test_philadelphia_spf_source_fetch() -> None:
    release_text = "2020Q1 release date: 2020-02-14\n2020Q2 release date: 2020-05-15\n"
    src = PhiladelphiaSPFMeanLevelSource(
        http_client=FakeHttpClient(
            {
                "meanlevel.xlsx": _sample_workbook_bytes(),
                "spf-release-dates.txt": release_text.encode(),
            }
        )
    )

    df = src.fetch(
        Query(
            table="philadelphia.spf.mean_level",
            columns=["value", "series_name", "survey_period", "release_date"],
            start=pd.Timestamp("2020-01-01", tz="UTC"),
            end=pd.Timestamp("2020-12-31", tz="UTC"),
        )
    )

    assert not df.empty
    expected = {
        "date",
        "entity_id",
        "asof_utc",
        "series_name",
        "survey_period",
        "release_date",
        "value",
    }
    assert expected.issubset(df.columns)
    assert set(df["survey_period"]) == {"2020Q1", "2020Q2"}


def test_release_calendar_with_carried_forward_years() -> None:
    release_text = (
        "Survey         True Deadline Date       News Release Date\r\n"
        "2020 Q1             2/11/20             2/14/20\r\n"
        "     Q2             5/12/20             5/15/20*\r\n"
    )
    src = PhiladelphiaSPFMeanLevelSource(
        http_client=FakeHttpClient(
            {
                "meanlevel.xlsx": _sample_workbook_bytes(),
                "spf-release-dates.txt": release_text.encode(),
            }
        )
    )
    result = src.fetch(
        Query(
            table=src.TABLE,
            columns=["value", "survey_period", "release_date"],
            asof=pd.Timestamp("2020-05-14", tz="UTC"),
        )
    )
    assert set(result["survey_period"]) == {"2020Q1"}
    assert set(result["release_date"]) == {pd.Timestamp("2020-02-14", tz="UTC")}
    both = src.fetch(Query(table=src.TABLE, columns=["value", "release_date"]))
    assert set(both["release_date"]) == {
        pd.Timestamp("2020-02-14", tz="UTC"),
        pd.Timestamp("2020-05-15", tz="UTC"),
    }


def test_release_calendar_keeps_utc_when_some_dates_are_unavailable() -> None:
    src = PhiladelphiaSPFMeanLevelSource(
        http_client=FakeHttpClient(
            {
                "meanlevel.xlsx": _sample_workbook_bytes(),
                "spf-release-dates.txt": b"2020 Q2        5/12/20        5/15/20\r\n",
            }
        )
    )
    result = src.fetch(Query(table=src.TABLE, columns=["value", "release_date", "survey_period"]))
    missing_release = result.loc[result["survey_period"] == "2020Q1"]
    assert missing_release["release_date"].isna().all()
    assert missing_release["date"].eq(pd.Timestamp("2020-03-31", tz="UTC")).all()
    explicit_release = result.loc[result["survey_period"] == "2020Q2"]
    assert explicit_release["release_date"].eq(pd.Timestamp("2020-05-15", tz="UTC")).all()
    assert explicit_release["asof_utc"].eq(pd.Timestamp("2020-05-16T04:00:00Z")).all()
    historical = src.fetch(
        Query(table=src.TABLE, columns=["survey_period"], asof=pd.Timestamp("2020-06-01", tz="UTC"))
    )
    assert set(historical["survey_period"]) == {"2020Q2"}


def test_spf_uses_the_workbook_clock_when_release_evidence_is_missing() -> None:
    workbook_acquired_at = pd.Timestamp("2026-12-07T09:00:00Z")
    calendar_acquired_at = pd.Timestamp("2026-12-07T10:00:00Z")
    clock = workbook_acquired_at
    workbook = _sample_workbook_bytes()

    class TimedClient:
        def get_bytes(self, *, artifact_name, **kwargs):
            nonlocal clock
            if artifact_name == "meanlevel.xlsx":
                clock = workbook_acquired_at
                return workbook
            clock = calendar_acquired_at
            return b"2020 Q2        5/12/20        5/15/20\r\n"

    source = PhiladelphiaSPFMeanLevelSource(http_client=TimedClient())
    source._now_fn = lambda: clock
    result = source.fetch(Query(source.TABLE, ["survey_period"], asof=workbook_acquired_at))

    assert set(result["survey_period"]) == {"2020Q1", "2020Q2"}
    availability = result.groupby("survey_period")["asof_utc"].first()
    assert availability["2020Q1"] == workbook_acquired_at
    assert availability["2020Q2"] == pd.Timestamp("2020-05-16T04:00:00Z")


def test_spf_calendar_resolves_short_year_from_survey_and_ignores_nonperiod_rows() -> None:
    workbook = _sample_workbook_bytes(pd.DataFrame({
        "YEAR": [1968, None, 1969],
        "QUARTER": [4, None, 5],
        "TBILL": [1.25, 99.0, 100.0],
    }))
    source = PhiladelphiaSPFMeanLevelSource(http_client=FakeHttpClient({
        "meanlevel.xlsx": workbook,
        "spf-release-dates.txt": b"1968 Q4        12/2/68        12/6/68\n",
    }))

    result = source.fetch(Query(table=source.TABLE, columns=["survey_period", "release_date"]))

    assert result["survey_period"].tolist() == ["1968Q4"]
    assert result["release_date"].tolist() == [pd.Timestamp("1968-12-06", tz="UTC")]
    assert result["value"].tolist() == [1.25]
