from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from alphaforge.data.public_web.cftc_cot import (
    CFTCCoTSource,
    CFTCDisaggregatedCoTSource,
    _publication_date,
)
from alphaforge.data.query import Query

_FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures/public_web/cftc_cot"


def _csv_to_zip_bytes(csv_path: Path) -> bytes:
    """Wrap a CSV fixture into a ZIP archive in memory."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(csv_path, arcname=csv_path.name)
    return buf.getvalue()


def _csv_text_to_zip_bytes(filename: str, csv_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(filename, csv_text)
    return buf.getvalue()


class _MockHttpClient:
    """Return pre-built ZIP bytes for any URL request."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def get_bytes(self, *, url: str, source: str, artifact_name: str, **kw) -> bytes:
        return self._payload


class _SequenceHttpClient:
    """Return a per-URL payload so tests can model partial archive failures."""

    def __init__(self, payloads: dict[str, bytes]) -> None:
        self._payloads = payloads
        self.calls: list[str] = []

    def get_bytes(self, *, url: str, source: str, artifact_name: str, **kw) -> bytes:
        self.calls.append(url)
        return self._payloads[url]


def _make_tff_source() -> CFTCCoTSource:
    csv_path = _FIXTURE_DIR / "sample.csv"
    zip_bytes = _csv_to_zip_bytes(csv_path)
    http = _MockHttpClient(zip_bytes)
    return CFTCCoTSource(
        http_client=http,
        file_urls=["file:///dummy.zip"],
    )


def _make_disagg_source() -> CFTCDisaggregatedCoTSource:
    csv_path = _FIXTURE_DIR / "sample_disagg.csv"
    zip_bytes = _csv_to_zip_bytes(csv_path)
    http = _MockHttpClient(zip_bytes)
    return CFTCDisaggregatedCoTSource(
        http_client=http,
        file_urls=["file:///dummy.zip"],
    )


def _make_tff_legacy_header_source() -> CFTCCoTSource:
    csv_path = _FIXTURE_DIR / "sample.csv"
    csv_text = csv_path.read_text()
    csv_text = csv_text.replace(
        "Report_Date_as_YYYY-MM-DD",
        "Report_Date_as_MM_DD_YYYY",
    )
    zip_bytes = _csv_text_to_zip_bytes("legacy_tff.csv", csv_text)
    http = _MockHttpClient(zip_bytes)
    return CFTCCoTSource(http_client=http, file_urls=["file:///dummy.zip"])


def _make_disagg_legacy_header_source() -> CFTCDisaggregatedCoTSource:
    csv_path = _FIXTURE_DIR / "sample_disagg.csv"
    csv_text = csv_path.read_text()
    csv_text = csv_text.replace(
        "Report_Date_as_YYYY-MM-DD",
        "Report_Date_as_MM_DD_YYYY",
    )
    zip_bytes = _csv_text_to_zip_bytes("legacy_disagg.csv", csv_text)
    http = _MockHttpClient(zip_bytes)
    return CFTCDisaggregatedCoTSource(http_client=http, file_urls=["file:///dummy.zip"])


def test_tff_archive_preserves_codes_and_row_level_date_variants() -> None:
    columns = (
        "CFTC Contract Market Code,Market and Exchange Names,{date},"
        "Lev_Money_Positions_Long_All,Lev_Money_Positions_Short_All\n"
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(
            "modern.csv",
            columns.format(date="Report_Date_as_YYYY-MM-DD")
            + "095741,MEXICAN PESO,2025-12-30,10,2\n",
        )
        zf.writestr(
            "legacy.csv",
            columns.format(date="As_of_Date_In_Form_YYMMDD")
            + "095741,MEXICAN PESO,260106,11,3\n",
        )
    source = CFTCCoTSource(
        http_client=_MockHttpClient(archive.getvalue()), file_urls=["file:///dummy.zip"]
    )

    result = source.fetch(Query(
        table=source.TABLE,
        columns=["long_positions", "publication_date"],
        start=pd.Timestamp("2026-01-01"),
        entities=["futures.mxn.lev_money.cftc"],
    ))

    assert result["long_positions"].tolist() == [10, 11]
    assert result["publication_date"].tolist() == list(
        pd.to_datetime(["2026-01-02", "2026-01-09"], utc=True)
    )


def test_tff_rejects_archive_with_unrecognizable_table() -> None:
    source = CFTCCoTSource(
        http_client=_MockHttpClient(_csv_text_to_zip_bytes("other.csv", "hello,value\n1,2\n")),
        file_urls=["file:///dummy.zip"],
    )

    with pytest.raises(RuntimeError, match="dummy.zip"):
        source.fetch(Query(table=source.TABLE, columns=["long_positions"]))


class TestCFTCCoTSource:
    def test_schemas(self) -> None:
        source = _make_tff_source()
        schemas = source.schemas()
        assert "cftc.cot.tff" in schemas
        schema = schemas["cftc.cot.tff"]
        assert schema.native_freq == "W"
        assert schema.time_semantics == "interval_end"
        assert "long_positions" in schema.required_columns
        assert "short_positions" in schema.required_columns

    def test_fetch_returns_rows(self) -> None:
        source = _make_tff_source()
        df = source.fetch(
            Query(
                table="cftc.cot.tff",
                columns=["long_positions", "short_positions"],
                start=pd.Timestamp("2026-01-01", tz="UTC"),
                end=pd.Timestamp("2026-02-01", tz="UTC"),
            )
        )
        assert not df.empty
        assert {
            "date",
            "entity_id",
            "asof_utc",
            "long_positions",
            "short_positions",
        }.issubset(df.columns)

    def test_entity_id_format(self) -> None:
        source = _make_tff_source()
        df = source.fetch(
            Query(
                table="cftc.cot.tff",
                columns=["long_positions", "short_positions"],
                start=pd.Timestamp("2026-01-01", tz="UTC"),
                end=pd.Timestamp("2026-02-01", tz="UTC"),
            )
        )
        entities = set(df["entity_id"].unique())
        # VIX leveraged money should produce this entity
        assert "futures.vix.lev_money.cftc" in entities
        # S&P 500 dealer should produce this entity
        assert "futures.sp500.dealer.cftc" in entities
        # All entities should follow the pattern futures.{code}.{category}.cftc
        for eid in entities:
            parts = eid.split(".")
            assert parts[0] == "futures"
            assert parts[-1] == "cftc"

    def test_entity_filter(self) -> None:
        source = _make_tff_source()
        df = source.fetch(
            Query(
                table="cftc.cot.tff",
                columns=["long_positions", "short_positions"],
                start=pd.Timestamp("2026-01-01", tz="UTC"),
                end=pd.Timestamp("2026-02-01", tz="UTC"),
                entities=["futures.vix.lev_money.cftc"],
            )
        )
        assert not df.empty
        assert df["entity_id"].eq("futures.vix.lev_money.cftc").all()

    def test_time_filter(self) -> None:
        source = _make_tff_source()
        # Only the first VIX row has report_date 2026-01-06 → pub_date 2026-01-09
        df = source.fetch(
            Query(
                table="cftc.cot.tff",
                columns=["long_positions", "short_positions"],
                start=pd.Timestamp("2026-01-05", tz="UTC"),
                end=pd.Timestamp("2026-01-12", tz="UTC"),
                entities=["futures.vix.lev_money.cftc"],
            )
        )
        assert not df.empty
        # Publication date for 2026-01-06 (Tue) → 2026-01-09 (Fri)
        dates = pd.DatetimeIndex(df["date"]).normalize()
        if dates.tz is not None:
            dates = dates.tz_convert(None)
        assert all(d <= pd.Timestamp("2026-01-12") for d in dates)

    def test_date_column_is_utc(self) -> None:
        source = _make_tff_source()
        df = source.fetch(
            Query(
                table="cftc.cot.tff",
                columns=["long_positions"],
                start=pd.Timestamp("2026-01-01", tz="UTC"),
                end=pd.Timestamp("2026-02-01", tz="UTC"),
            )
        )
        assert str(df["date"].dtype).startswith("datetime64[") and "UTC" in str(df["date"].dtype)

    def test_publication_date_is_friday(self) -> None:
        """Publication date should always be a Friday (3 bdays after Tuesday report)."""
        source = _make_tff_source()
        df = source.fetch(
            Query(
                table="cftc.cot.tff",
                columns=["long_positions", "short_positions", "publication_date"],
                start=pd.Timestamp("2026-01-01", tz="UTC"),
                end=pd.Timestamp("2026-02-01", tz="UTC"),
            )
        )
        # The date column IS the publication date
        pub_dates = pd.DatetimeIndex(df["date"])
        day_of_week = pub_dates.dayofweek
        # 4 = Friday
        assert (
            day_of_week == 4
        ).all(), f"Expected all Fridays, got day_of_week={day_of_week.unique()}"

    def test_all_trader_categories(self) -> None:
        source = _make_tff_source()
        df = source.fetch(
            Query(
                table="cftc.cot.tff",
                columns=["long_positions", "short_positions", "trader_category"],
                start=pd.Timestamp("2026-01-01", tz="UTC"),
                end=pd.Timestamp("2026-02-01", tz="UTC"),
                entities=[
                    "futures.vix.lev_money.cftc",
                    "futures.vix.dealer.cftc",
                    "futures.vix.asset_mgr.cftc",
                    "futures.vix.other_rept.cftc",
                ],
            )
        )
        entities = set(df["entity_id"].unique())
        assert "futures.vix.lev_money.cftc" in entities
        assert "futures.vix.dealer.cftc" in entities
        assert "futures.vix.asset_mgr.cftc" in entities
        assert "futures.vix.other_rept.cftc" in entities

    def test_legacy_report_date_header_is_parsed(self) -> None:
        source = _make_tff_legacy_header_source()
        df = source.fetch(
            Query(
                table="cftc.cot.tff",
                columns=["long_positions"],
                start=pd.Timestamp("2026-01-01", tz="UTC"),
                end=pd.Timestamp("2026-02-01", tz="UTC"),
                entities=["futures.vix.lev_money.cftc"],
            )
        )
        assert not df.empty
        assert pd.Timestamp(df["date"].iloc[0]) == pd.Timestamp("2026-01-09", tz="UTC")

    def test_year_urls_use_historical_batch_before_2010(self) -> None:
        source = CFTCCoTSource(file_urls=None)
        assert source._year_urls(2008, 2018) == [
            "https://www.cftc.gov/files/dea/history/fin_fut_txt_2006_2016.zip",
            "https://www.cftc.gov/files/dea/history/fut_fin_txt_2017.zip",
            "https://www.cftc.gov/files/dea/history/fut_fin_txt_2018.zip",
        ]

    def test_unknown_table_raises(self) -> None:
        source = _make_tff_source()
        with pytest.raises(ValueError, match="Unknown table"):
            source.fetch(
                Query(
                    table="bad.table",
                    columns=["long_positions"],
                    start=pd.Timestamp("2026-01-01", tz="UTC"),
                    end=pd.Timestamp("2026-02-01", tz="UTC"),
                )
            )

    def test_archive_failures_raise_instead_of_silently_skipping_years(self) -> None:
        csv_path = _FIXTURE_DIR / "sample.csv"
        good_zip = _csv_to_zip_bytes(csv_path)
        source = CFTCCoTSource(
            http_client=_SequenceHttpClient(
                {
                    "file:///broken_2025.zip": b"not-a-zip",
                    "file:///good_2026.zip": good_zip,
                }
            ),
            file_urls=["file:///broken_2025.zip", "file:///good_2026.zip"],
        )

        with pytest.raises(RuntimeError, match="file:///broken_2025.zip"):
            source.fetch(
                Query(
                    table="cftc.cot.tff",
                    columns=["long_positions"],
                    start=pd.Timestamp("2025-01-01", tz="UTC"),
                    end=pd.Timestamp("2026-02-01", tz="UTC"),
                )
            )


class TestCFTCDisaggregatedCoTSource:
    def test_schemas(self) -> None:
        source = _make_disagg_source()
        schemas = source.schemas()
        assert "cftc.cot.disagg" in schemas
        schema = schemas["cftc.cot.disagg"]
        assert schema.native_freq == "W"
        assert schema.time_semantics == "interval_end"
        assert "long_positions" in schema.required_columns
        assert "short_positions" in schema.required_columns

    def test_fetch_returns_rows(self) -> None:
        source = _make_disagg_source()
        df = source.fetch(
            Query(
                table="cftc.cot.disagg",
                columns=["long_positions", "short_positions"],
                start=pd.Timestamp("2026-01-01", tz="UTC"),
                end=pd.Timestamp("2026-02-01", tz="UTC"),
            )
        )
        assert not df.empty
        assert {
            "date",
            "entity_id",
            "asof_utc",
            "long_positions",
            "short_positions",
        }.issubset(df.columns)

    def test_entity_ids_use_commodity_contract_codes(self) -> None:
        source = _make_disagg_source()
        df = source.fetch(
            Query(
                table="cftc.cot.disagg",
                columns=["long_positions", "short_positions"],
                start=pd.Timestamp("2026-01-01", tz="UTC"),
                end=pd.Timestamp("2026-02-01", tz="UTC"),
            )
        )
        entities = set(df["entity_id"].unique())
        assert "futures.wheat_srw.prod_merc.cftc" in entities
        assert "futures.gold.swap.cftc" in entities

    @pytest.mark.parametrize("contract", [None, "soybeans", "soybean_oil", "soybean_meal"])
    def test_soybean_products_keep_distinct_entities_and_values(self, contract) -> None:
        raw = pd.DataFrame(
            {
                "Market_and_Exchange_Names": [
                    "SOYBEANS - CHICAGO BOARD OF TRADE",
                    "Soybean Oil - CHICAGO BOARD OF TRADE",
                    "soybean meal - CHICAGO BOARD OF TRADE",
                ],
                "Report_Date_as_YYYY-MM-DD": ["2026-01-06"] * 3,
                "Prod_Merc_Positions_Long_All": [10, 20, 30],
                "Prod_Merc_Positions_Short_All": [1, 2, 3],
            }
        )
        source = CFTCDisaggregatedCoTSource(
            http_client=_MockHttpClient(_csv_text_to_zip_bytes("soy.csv", raw.to_csv(index=False))),
            file_urls=["file:///soy.zip"],
        )
        expected = {
            "futures.soybeans.prod_merc.cftc": 10,
            "futures.soybean_oil.prod_merc.cftc": 20,
            "futures.soybean_meal.prod_merc.cftc": 30,
        }
        entities = [f"futures.{contract}.prod_merc.cftc"] if contract else None
        if entities:
            expected = {entity: expected[entity] for entity in entities}

        result = source.fetch(
            Query(table=source.TABLE, columns=["long_positions"], entities=entities)
        )

        assert result["entity_id"].is_unique
        assert result.set_index("entity_id")["long_positions"].to_dict() == expected


    def test_entity_filter(self) -> None:
        source = _make_disagg_source()
        df = source.fetch(
            Query(
                table="cftc.cot.disagg",
                columns=["long_positions", "short_positions"],
                start=pd.Timestamp("2026-01-01", tz="UTC"),
                end=pd.Timestamp("2026-02-01", tz="UTC"),
                entities=["futures.wheat_srw.m_money.cftc"],
            )
        )
        assert not df.empty
        assert df["entity_id"].eq("futures.wheat_srw.m_money.cftc").all()

    def test_missing_spread_columns_are_nan(self) -> None:
        source = _make_disagg_source()
        df = source.fetch(
            Query(
                table="cftc.cot.disagg",
                columns=["spread_positions", "trader_category"],
                start=pd.Timestamp("2026-01-01", tz="UTC"),
                end=pd.Timestamp("2026-02-01", tz="UTC"),
                entities=["futures.wheat_srw.prod_merc.cftc"],
            )
        )
        assert not df.empty
        assert df["trader_category"].eq("prod_merc").all()
        assert df["spread_positions"].isna().all()

    def test_legacy_report_date_header_is_parsed(self) -> None:
        source = _make_disagg_legacy_header_source()
        df = source.fetch(
            Query(
                table="cftc.cot.disagg",
                columns=["long_positions"],
                start=pd.Timestamp("2026-01-01", tz="UTC"),
                end=pd.Timestamp("2026-02-01", tz="UTC"),
                entities=["futures.wheat_srw.prod_merc.cftc"],
            )
        )
        assert not df.empty
        assert pd.Timestamp(df["date"].iloc[0]) == pd.Timestamp("2026-01-09", tz="UTC")

    def test_year_urls_use_historical_batch_before_2010(self) -> None:
        source = CFTCDisaggregatedCoTSource(file_urls=None)
        assert source._year_urls(2008, 2018) == [
            "https://www.cftc.gov/files/dea/history/fut_disagg_txt_hist_2006_2016.zip",
            "https://www.cftc.gov/files/dea/history/fut_disagg_txt_2017.zip",
            "https://www.cftc.gov/files/dea/history/fut_disagg_txt_2018.zip",
        ]


class TestPublicationDate:
    def test_tuesday_to_friday(self) -> None:
        dates = pd.Series([pd.Timestamp("2026-01-06", tz="UTC")])  # Tuesday
        pub = _publication_date(dates)
        assert pub.iloc[0].dayofweek == 4  # Friday
        assert pub.iloc[0] == pd.Timestamp("2026-01-09", tz="UTC")

    def test_nat_passthrough(self) -> None:
        dates = pd.Series([pd.NaT])
        pub = _publication_date(dates)
        assert pd.isna(pub.iloc[0])


@pytest.mark.parametrize(
    ("source_cls", "fixture", "entity", "category"),
    [
        (CFTCCoTSource, "sample.csv", "futures.vix.lev_money.cftc", "lev_money"),
        (
            CFTCDisaggregatedCoTSource,
            "sample_disagg.csv",
            "futures.wheat_srw.prod_merc.cftc",
            "prod_merc",
        ),
    ],
)
@pytest.mark.parametrize("start", ["2025-01-01", "2025-01-03", "2025-01-06"])
def test_cot_archive_years_follow_report_dates(source_cls, fixture, entity, category, start):
    raw = pd.read_csv(_FIXTURE_DIR / fixture).iloc[[0]].copy()
    previous = pd.concat([raw, raw], ignore_index=True)
    previous["Report_Date_as_YYYY-MM-DD"] = ["2024-12-24", "2024-12-31"]
    current = raw.copy()
    current["Report_Date_as_YYYY-MM-DD"] = ["2025-01-07"]
    previous_url = source_cls.URL_TEMPLATE.format(year=2024)
    current_url = source_cls.URL_TEMPLATE.format(year=2025)
    http = _SequenceHttpClient(
        {
            previous_url: _csv_text_to_zip_bytes("2024.csv", previous.to_csv(index=False)),
            current_url: _csv_text_to_zip_bytes("2025.csv", current.to_csv(index=False)),
        }
    )
    source = source_cls(http_client=http, trader_categories=[category])

    result = source.fetch(
        Query(
            table=source.TABLE,
            columns=["publication_date"],
            start=pd.Timestamp(start, tz="UTC"),
            end=pd.Timestamp("2025-01-10", tz="UTC"),
            entities=[entity],
        )
    )

    expected_dates = ["2025-01-03", "2025-01-10"] if start <= "2025-01-03" else ["2025-01-10"]
    expected_urls = [previous_url, current_url] if start <= "2025-01-03" else [current_url]
    assert http.calls == expected_urls
    assert result["date"].tolist() == list(pd.to_datetime(expected_dates, utc=True))
    assert result["publication_date"].equals(result["date"])
    assert result["asof_utc"].equals(result["date"])
    assert result["entity_id"].eq(entity).all()
    expected_value = raw[f"{category.title()}_Positions_Long_All"].iloc[0]
    assert result["long_positions"].eq(expected_value).all()


@pytest.mark.parametrize("source_cls", [CFTCCoTSource, CFTCDisaggregatedCoTSource])
def test_cot_preceding_report_year_failure_is_not_skipped(source_cls):
    previous_url = source_cls.URL_TEMPLATE.format(year=2024)
    current_url = source_cls.URL_TEMPLATE.format(year=2025)
    http = _SequenceHttpClient(
        {
            previous_url: b"broken archive",
            current_url: _csv_text_to_zip_bytes("2025.csv", "report_date\n2025-01-07\n"),
        }
    )
    source = source_cls(http_client=http)

    with pytest.raises(RuntimeError, match=previous_url):
        source.fetch(
            Query(
                table=source.TABLE,
                columns=["long_positions"],
                start=pd.Timestamp("2025-01-01", tz="UTC"),
                end=pd.Timestamp("2025-01-03", tz="UTC"),
            )
        )

    assert http.calls == [previous_url]
