"""Philadelphia Fed SPF mean-level historical forecast loader."""

from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd

from alphaforge.data.query import Query

from .base import PublicWebSourceBase
from .http import CachedHttpClient
from .schema_helpers import table_schema
from .tabular import available_after_release_date
from .utils import (
    ensure_date_utc,
    make_entity_id,
    snake_case,
)


class PhiladelphiaSPFMeanLevelSource(PublicWebSourceBase):
    """Historical mean SPF forecasts from the Philadelphia Fed."""

    name: str = "philadelphia_spf"
    TABLE = "philadelphia.spf.mean_level"
    WORKBOOK_URL = (
        "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
        "survey-of-professional-forecasters/historical-data/meanlevel.xlsx"
    )
    RELEASE_URL = (
        "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
        "survey-of-professional-forecasters/spf-release-dates.txt"
    )

    _PERIOD_PATTERN = re.compile(r"(?P<year>\d{4})\s*[:/-]?\s*Q(?P<quarter>[1-4])", re.I)
    _CONTINUATION_PATTERN = re.compile(r"^\s+Q(?P<quarter>[1-4])\s+", re.I)
    _DATE_PATTERN = re.compile(
        r"("
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},\s+\d{4}"
        r"|"
        r"\d{4}-\d{2}-\d{2}"
        r"|"
        r"\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})(?!\d)"
        r")",
        re.I,
    )

    def __init__(
        self,
        *,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
        workbook_url: str | None = None,
        release_url: str | None = None,
    ) -> None:
        super().__init__(http_client=http_client, cache_dir=cache_dir)
        self._workbook_url = workbook_url or self.WORKBOOK_URL
        self._release_url = release_url or self.RELEASE_URL

    def schemas(self):
        return {
            self.TABLE: table_schema(
                self.TABLE,
                required_columns=["value"],
                canonical_columns=[
                    "value",
                    "sheet_name",
                    "series_name",
                    "survey_period",
                    "release_date",
                ],
                native_freq="Q",
                time_semantics="point",
                release_time_column="release_date",
            )
        }

    def _load_workbook(self) -> tuple[dict[str, pd.DataFrame], pd.Timestamp]:
        payload, retrieved_at = self._get_response(
            url=self._workbook_url,
            source="philadelphia_spf",
            artifact_name="meanlevel.xlsx",
        )
        return pd.read_excel(io.BytesIO(payload), sheet_name=None), retrieved_at

    def _load_release_calendar(self) -> pd.DataFrame:
        payload = self._http.get_bytes(
            url=self._release_url,
            source="philadelphia_spf",
            artifact_name="spf-release-dates.txt",
        )
        text = payload.decode("utf-8", errors="ignore")
        records: list[dict[str, object]] = []
        year: str | None = None
        for line in text.splitlines():
            period_match = self._PERIOD_PATTERN.search(line)
            if period_match is not None:
                year = period_match.group("year")
            else:
                period_match = self._CONTINUATION_PATTERN.match(line)
            if period_match is None or year is None:
                continue
            date_matches = self._DATE_PATTERN.findall(line)
            if not date_matches:
                continue
            release_text = date_matches[-1]
            date_prefix, separator, year_token = release_text.rpartition("/")
            if separator and len(year_token) == 2:
                survey_year = int(year)
                release_year = (survey_year // 100) * 100 + int(year_token)
                if release_year > survey_year + 50:
                    release_year -= 100
                elif release_year < survey_year - 50:
                    release_year += 100
                release_text = f"{date_prefix}/{release_year}"
            release_date = pd.to_datetime(release_text, errors="coerce")
            if pd.isna(release_date):
                continue
            survey_period = f"{year}Q{period_match.group('quarter')}"
            records.append(
                {
                    "survey_period": survey_period,
                    "release_date": pd.Timestamp(release_date),
                }
            )
        if not records:
            return pd.DataFrame(columns=["survey_period", "release_date"])
        release_df = pd.DataFrame(records).drop_duplicates("survey_period")
        release_df["release_date"] = ensure_date_utc(release_df["release_date"])
        return release_df

    @staticmethod
    def _fallback_date(periods: pd.Series) -> pd.Series:
        labels = periods.astype(str).str.upper().str.replace(" ", "", regex=False)
        out = pd.PeriodIndex(labels, freq="Q").to_timestamp(how="end")
        return ensure_date_utc(pd.Series(out, index=periods.index))

    @staticmethod
    def _clean_sheet(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out.columns = [str(col).strip() for col in out.columns]
        out = out.dropna(how="all")
        out = out.dropna(axis=1, how="all")
        unnamed = [col for col in out.columns if col.lower().startswith("unnamed:")]
        if unnamed:
            out = out.drop(columns=unnamed)
        return out.reset_index(drop=True)

    def _flatten_sheet(self, sheet_name: str, frame: pd.DataFrame) -> pd.DataFrame:
        cleaned = self._clean_sheet(frame)
        if cleaned.empty:
            return pd.DataFrame()

        upper_columns = {col.upper(): col for col in cleaned.columns}
        year_col = upper_columns.get("YEAR")
        quarter_col = upper_columns.get("QUARTER")
        date_col = (
            upper_columns.get("DATE")
            or upper_columns.get("RELEASE_DATE")
            or upper_columns.get("SURVEY_DATE")
        )

        id_columns = [col for col in [year_col, quarter_col, date_col] if col is not None]
        if year_col is not None and quarter_col is not None:
            years = pd.to_numeric(cleaned[year_col], errors="coerce")
            quarters = pd.to_numeric(cleaned[quarter_col], errors="coerce")
            valid = years.between(1000, 9999) & years.mod(1).eq(0) & quarters.isin([1, 2, 3, 4])
            survey_period = (
                years.where(valid).astype("Int64").astype("string")
                + "Q"
                + quarters.where(valid).astype("Int64").astype("string")
            )
        elif date_col is not None:
            dates = ensure_date_utc(cleaned[date_col]).dt.tz_localize(None)
            survey_period = dates.dt.to_period("Q").astype("string").where(dates.notna())
        elif year_col is not None:
            years = pd.to_numeric(cleaned[year_col], errors="coerce")
            valid = years.between(1000, 9999) & years.mod(1).eq(0)
            survey_period = years.where(valid).astype("Int64").astype("string") + "Q4"
        else:
            return pd.DataFrame()

        value_columns = [col for col in cleaned.columns if col not in id_columns]
        if not value_columns:
            return pd.DataFrame()

        melted = cleaned.assign(survey_period=survey_period).melt(
            id_vars=["survey_period"],
            value_vars=value_columns,
            var_name="series_name",
            value_name="value",
        )
        melted["value"] = pd.to_numeric(melted["value"], errors="coerce")
        melted = melted.dropna(subset=["value", "survey_period"]).copy()
        if melted.empty:
            return pd.DataFrame()

        melted["sheet_name"] = sheet_name
        melted["entity_id"] = [
            make_entity_id("spf", snake_case(sheet_name), snake_case(series_name))
            for series_name in melted["series_name"]
        ]
        return melted.reset_index(drop=True)

    def _to_long(self) -> pd.DataFrame:
        workbook, retrieved_at = self._load_workbook()
        release_calendar = self._load_release_calendar()
        frames = [self._flatten_sheet(sheet_name, frame) for sheet_name, frame in workbook.items()]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            return self._empty_frame(self._schema())

        long = pd.concat(frames, ignore_index=True)
        if not release_calendar.empty:
            long = long.merge(release_calendar, on="survey_period", how="left")
        else:
            long["release_date"] = pd.NaT

        long["release_date"] = ensure_date_utc(long["release_date"])
        long["date"] = long["release_date"].copy()
        missing_release = long["release_date"].isna()
        if missing_release.any():
            long.loc[missing_release, "date"] = self._fallback_date(
                long.loc[missing_release, "survey_period"]
            )

        long["asof_utc"] = available_after_release_date(
            long["release_date"], timezone="America/New_York"
        ).fillna(retrieved_at)
        return long.sort_values(["date", "sheet_name", "series_name"]).reset_index(drop=True)

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)

        long = self._to_long()
        return self._finalize(
            long,
            q=q,
            schema=self._schema(),
            sort_by=["date", "sheet_name", "series_name"],
        )
