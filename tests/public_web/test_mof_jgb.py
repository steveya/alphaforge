from __future__ import annotations

import pandas as pd
import pytest

from alphaforge.data.public_web.mof_jgb import MOFJGBYieldCurveSource
from alphaforge.data.query import Query

from ._fake_http import FakeHttpClient


def test_mof_jgb_source_fetch() -> None:
    csv = (
        "Date,1Y,2Y,5Y,10Y\n"
        "2020-01-06,-0.10,-0.05,0.01,0.08\n"
        "2020-01-07,-0.09,-0.04,0.02,0.09\n"
    )
    http = FakeHttpClient({"jgbcme.csv": csv.encode()})
    src = MOFJGBYieldCurveSource(http_client=http)

    df = src.fetch(
        Query(
            table="mof.jgb.yields",
            columns=["yield_pct"],
            start=pd.Timestamp("2020-01-01", tz="UTC"),
            end=pd.Timestamp("2020-12-31", tz="UTC"),
        )
    )

    assert not df.empty
    assert {"date", "entity_id", "asof_utc", "yield_pct"}.issubset(df.columns)
    assert src.fetch(
        Query(table=src.TABLE, columns=[], asof=pd.Timestamp("2020-01-07", tz="UTC"))
    ).empty

    wide = src.fetch_wide(Query(table=src.TABLE, columns=["yield_pct"]))
    assert wide["10Y"].tolist() == [0.08, 0.09]


def test_mof_jgb_fetch_combines_archive_and_current_history() -> None:
    historical = b"Date,1Y,2Y,5Y,10Y\n2019-12-31,1,2,5,10\n2020-01-06,-1,-2,-5,-10\n"
    current = b"Date,1Y,2Y,5Y,10Y\n2020-01-06,1,2,5,10\n2020-01-07,2,3,6,11\n"
    source = MOFJGBYieldCurveSource(http_client=FakeHttpClient({
        "landing.html": b'<a href="jgb-cme-historical.csv">Historical</a>',
        "jgb-cme-historical.csv": historical,
        "jgbcme.csv": current,
    }))

    result = source.fetch_wide()

    assert result["10Y"].tolist() == [10, 10, 11]


def test_mof_jgb_prefers_current_only_after_that_artifact_is_available(monkeypatch) -> None:
    files = {
        "jgb-cme-historical.csv": b"Date,1Y,2Y,5Y,10Y\n2020-01-06,1,2,5,10\n",
        "jgbcme.csv": b"Date,1Y,2Y,5Y,10Y\n2020-01-06,2,3,6,11\n",
    }
    source = MOFJGBYieldCurveSource(http_client=FakeHttpClient({
        "landing.html": b'<a href="jgb-cme-historical.csv">Historical</a>',
        **files,
    }))
    archive_clock = pd.Timestamp("2026-01-07T12:00:00Z")
    current_clock = pd.Timestamp("2026-01-08T12:00:00Z")

    def csv_response(*, url, source, artifact_name):
        acquired_at = current_clock if artifact_name == "jgbcme.csv" else archive_clock
        return files[artifact_name], acquired_at

    monkeypatch.setattr(source, "_get_response", csv_response, raising=False)
    # An already acquired archive can cover a cutoff before the current CSV was acquired.
    historical = source.fetch_wide(Query(source.TABLE, [], asof=archive_clock))
    latest = source.fetch_wide(Query(source.TABLE, [], asof=current_clock))

    assert historical["10Y"].tolist() == [10.]
    assert latest["10Y"].tolist() == [11.]


def test_mof_reports_failure_when_no_candidate_can_be_loaded() -> None:
    source = MOFJGBYieldCurveSource(http_client=FakeHttpClient({
        "jgbcme.csv": b"unrecognized,title\nnot,jgb-yields\n",
    }))

    with pytest.raises(RuntimeError, match="jgbcme.csv"):
        source.fetch(Query(table=source.TABLE, columns=[]))
