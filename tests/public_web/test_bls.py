from __future__ import annotations

import pandas as pd

from alphaforge.data.public_web.bls import BLSDataSource
from alphaforge.data.query import Query


def test_bls_source_fetch() -> None:
    def provider(series_ids, start_year, end_year):
        return {
            "Results": {
                "series": [
                    {
                        "seriesID": series_ids[0],
                        "data": [{"year": "2020", "period": "M01", "value": "258.678"}],
                    }
                ]
            }
        }

    src = BLSDataSource(response_provider=provider)
    df = src.fetch(
        Query(table="bls_series", columns=["value"], entities=["cuur0000sa0"])
    )
    assert not df.empty
    assert {"date", "entity_id", "asof_utc", "value"}.issubset(df.columns)


def test_bls_batches_long_ranges_and_ignores_annual_averages(monkeypatch) -> None:
    monkeypatch.delenv("BLS_API_KEY", raising=False)
    calls = []

    def provider(series_ids, start_year, end_year):
        calls.append((series_ids, start_year, end_year))
        return {
            "status": "REQUEST_SUCCEEDED",
            "Results": {
                "series": [
                    {
                        "seriesID": series_ids[0],
                        "data": [
                            {"year": str(start_year), "period": "M13", "value": "100"},
                            {"year": str(start_year), "period": "M01", "value": "99"},
                        ],
                    }
                ]
            },
        }

    src = BLSDataSource(response_provider=provider)
    df = src.fetch(Query(src.TABLE, ["value"], start="2000-01-01", end="2020-12-31",
                         entities=["CUUR0000SA0", "cuur0000sa0"]))
    assert calls == [
        (["CUUR0000SA0"], 2000, 2009),
        (["CUUR0000SA0"], 2010, 2019),
        (["CUUR0000SA0"], 2020, 2020),
    ]
    assert df["entity_id"].tolist() == ["cuur0000sa0"] * 3
    assert df["date"].tolist() == list(pd.to_datetime(
        ["2000-01-31", "2010-01-31", "2020-01-31"], utc=True
    ))
    assert df["value"].tolist() == [99, 99, 99]


def test_bls_cutoff_uses_response_availability(monkeypatch) -> None:
    started = pd.Timestamp("2025-01-03T12:00:00Z")
    finished = started + pd.Timedelta(seconds=2)
    clock = started

    def provider(series_ids, start_year, end_year):
        nonlocal clock
        clock = finished
        return {
            "Results": {"series": [{
                "seriesID": series_ids[0],
                "data": [{"year": "2024", "period": "M12", "value": "100"}],
            }]}
        }

    source = BLSDataSource(response_provider=provider)
    monkeypatch.setattr(source, "_now_fn", lambda: clock)
    args = {"table": source.TABLE, "columns": ["value"], "entities": ["CUUR0000SA0"]}
    assert source.fetch(Query(**args, asof=started + pd.Timedelta(seconds=1))).empty
    clock = started
    result = source.fetch(Query(**args, asof=finished))
    assert result["asof_utc"].tolist() == [finished]
