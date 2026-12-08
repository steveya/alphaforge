from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from alphaforge.data.query import Query

from .archive import (
    ArchiveFetchPlanEntry,
    discover_archive_fetches,
    plan_archive_fetches,
    read_zip_members,
)
from .base import PublicWebSourceBase
from .http import CachedHttpClient
from .parsing import parse_csv_bytes, parse_xlsx_bytes
from .schema_helpers import table_schema
from .tabular import available_after_release_date
from .utils import (
    coalesce_columns,
    ensure_date_utc,
    ensure_utc,
    first_existing,
    make_entity_id,
    to_float,
)


class CFTCWeeklySwapsSource(PublicWebSourceBase):
    name: str = "cftc_swaps_weekly"
    TABLE = "cftc.swaps.weekly"
    ARCHIVE_URL = "https://www.cftc.gov/MarketReports/SwapsReports/Archive/index.htm"

    def __init__(
        self,
        *,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
        archive_url: str | None = None,
        file_urls: list[str] | None = None,
        now_fn: Callable[[], pd.Timestamp] | None = None,
    ) -> None:
        super().__init__(http_client=http_client, cache_dir=cache_dir, now_fn=now_fn)
        self._archive_url = archive_url or self.ARCHIVE_URL
        self._file_urls = file_urls

    def schemas(self):
        return {
            self.TABLE: table_schema(
                self.TABLE,
                required_columns=["value"],
                canonical_columns=[
                    "value",
                    "report_name",
                    "metric",
                    "currency",
                    "maturity_bucket",
                    "participant_type",
                ],
                native_freq="W",
                time_semantics="interval_end",
            )
        }

    def _discover_file_urls(self, q: Query):
        if self._file_urls is not None:
            return plan_archive_fetches(
                self._file_urls,
                years=None,
                fallback_artifact_prefix="cftc_swaps_weekly",
            )

        payload = self._http.get_bytes(
            url=self._archive_url,
            source="cftc_swaps_weekly",
            artifact_name="archive_index.html",
        )
        html = payload.decode(errors="ignore")
        planned = discover_archive_fetches(
            html,
            base_url=self._archive_url,
            suffixes=(".xlsx", ".xls", ".csv", ".zip"),
            fallback_artifact_prefix="cftc_swaps_weekly",
        )
        if not planned:
            raise RuntimeError(
                f"CFTC swaps archive {self._archive_url} lists no supported tabular exports. "
                "Provide normalized report files via file_urls."
            )
        # Retain undated links for row-level filtering and leave omitted bounds open.
        return [
            entry
            for entry in planned
            if entry.year is None
            or (
                (q.start is None or entry.year >= q.start.year)
                and (q.end is None or entry.year <= q.end.year)
            )
        ]

    def _read_file(self, planned: ArchiveFetchPlanEntry) -> tuple[list[pd.DataFrame], pd.Timestamp]:
        path = urlparse(planned.url).path.lower()
        payload, retrieved_at = self._get_response(
            url=planned.url,
            source="cftc_swaps_weekly",
            artifact_name=planned.artifact_name,
        )
        members = (
            read_zip_members(payload, suffixes=(".csv", ".xlsx", ".xls"))
            if path.endswith(".zip")
            else [(path, payload)]
        )
        if not members:
            raise ValueError("No supported swaps report table in archive")
        frames = [
            parse_csv_bytes(data) if name.lower().endswith(".csv") else parse_xlsx_bytes(data)
            for name, data in members
        ]
        return frames, retrieved_at

    def _to_long(
        self, frame: pd.DataFrame, report_name: str, retrieved_at: pd.Timestamp,
    ) -> pd.DataFrame:
        if frame.empty:
            return frame

        out = pd.DataFrame(index=frame.index)
        date_columns = ("week_ending", "date", "report_date")
        if first_existing(frame, *date_columns) is None:
            raise ValueError("Swaps report has no date column")
        out["date"] = ensure_date_utc(coalesce_columns(frame, date_columns))
        if out["date"].isna().any():
            raise ValueError("Swaps report includes unparseable dates")
        out["report_name"] = report_name

        out["metric"] = (
            frame[first_existing(frame, "metric")].astype(str)
            if first_existing(frame, "metric")
            else "value"
        )
        out["currency"] = (
            frame[first_existing(frame, "currency", "ccy")].astype(str).str.lower()
            if first_existing(frame, "currency", "ccy")
            else "all"
        )
        out["maturity_bucket"] = (
            frame[first_existing(frame, "maturity_bucket", "bucket", "tenor")]
            .astype(str)
            .str.lower()
            if first_existing(frame, "maturity_bucket", "bucket", "tenor")
            else "all"
        )
        out["participant_type"] = (
            frame[first_existing(frame, "participant_type", "participant")]
            .astype(str)
            .str.lower()
            .str.replace(" ", "_", regex=False)
            if first_existing(frame, "participant_type", "participant")
            else "all"
        )

        value_col = first_existing(
            frame, "value", "notional", "amount", "trade_count", "count"
        )
        if value_col is None:
            numeric_cols = [
                c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])
            ]
            value_col = numeric_cols[0] if numeric_cols else frame.columns[-1]
        out["value"] = to_float(frame[value_col])

        out["entity_id"] = [
            make_entity_id(
                "rates",
                "irs",
                ccy,
                bucket,
                metric,
                "cftc",
                participant,
            )
            for ccy, bucket, metric, participant in zip(
                out["currency"],
                out["maturity_bucket"],
                out["metric"],
                out["participant_type"],
            )
        ]

        raw_release_times = coalesce_columns(
            frame, ["asof_utc", "publication_time_utc", "release_time_utc"]
        )
        release_text = raw_release_times.map(str)
        release_times = ensure_utc(release_text)
        has_clock = release_text.str.contains(r"[T\s]\d{1,2}:\d{2}", case=False, na=False)
        # Excel can decode a date cell as a timezone-naive midnight datetime.
        workbook_date = raw_release_times.map(
            lambda value: isinstance(value, datetime)
            and pd.notna(value)
            and value.tzinfo is None
            and value.time() == time.min
        )
        date_only = ~has_clock | workbook_date
        release_dates = ensure_date_utc(coalesce_columns(frame, ["publication_date", "release_date"]))
        release_dates = release_dates.fillna(release_times.where(date_only).dt.normalize())
        date_availability = available_after_release_date(release_dates, timezone="America/New_York")
        out["asof_utc"] = release_times.mask(date_only).fillna(date_availability).fillna(retrieved_at)
        return out

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)

        frames: list[pd.DataFrame] = []
        for planned in self._discover_file_urls(q):
            try:
                parsed_frames, retrieved_at = self._read_file(planned)
                for parsed in parsed_frames:
                    long_df = self._to_long(parsed, planned.artifact_name, retrieved_at)
                    if not long_df.empty:
                        frames.append(long_df)
            except Exception as exc:
                raise RuntimeError(f"Failed to load CFTC swaps report {planned.url}") from exc

        schema = self._schema()
        if not frames:
            return self._empty_frame(schema)

        out = pd.concat(frames, ignore_index=True)
        return self._finalize(out, q=q, schema=schema, sort_by=[])
