from __future__ import annotations

import json
import os
from dataclasses import replace
from urllib.request import Request, urlopen

import pandas as pd

from alphaforge.data.query import Query

from .base import PublicWebSourceBase
from .schema_helpers import single_value_schema
from .utils import make_entity_id


class BLSDataSource(PublicWebSourceBase):
    name = "bls"
    TABLE = "bls_series"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_url: str = "https://api.bls.gov/publicAPI/v2/timeseries/data/",
        chunk_size: int = 25,
        response_provider=None,
    ) -> None:
        super().__init__()
        self._api_key = api_key or os.getenv("BLS_API_KEY")
        self._api_url = api_url
        if chunk_size < 1:
            raise ValueError("BLS chunk_size must be positive")
        self._chunk_size = min(chunk_size, 50 if self._api_key else 25)
        self._years_per_request = 20 if self._api_key else 10
        self._response_provider = response_provider

    def schemas(self):
        return {
            self.TABLE: single_value_schema(
                self.TABLE,
                native_freq="M",
                time_semantics="point",
            )
        }

    def _call(self, series_ids: list[str], start_year: int, end_year: int) -> dict:
        if self._response_provider is not None:
            return self._response_provider(series_ids, start_year, end_year)

        body = {
            "seriesid": series_ids,
            "startyear": str(start_year),
            "endyear": str(end_year),
        }
        if self._api_key:
            body["registrationkey"] = self._api_key

        data = json.dumps(body).encode("utf-8")
        req = Request(
            self._api_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _month_end(year: str, period: str) -> pd.Timestamp | None:
        if not (len(period) == 3 and period[0] == "M" and period[1:].isdigit()):
            return None
        month = int(period[1:])
        if not 1 <= month <= 12:  # M13 is the annual average.
            return None
        start = pd.to_datetime(f"{year}-{month:02d}", format="%Y-%m", errors="coerce", utc=True)
        return start + pd.offsets.MonthEnd(0) if pd.notna(start) else None

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)
        schema = self._schema()
        entities = self._require_entities(
            q,
            error_message="BLSDataSource requires q.entities with BLS series ids",
        )
        series_ids = list(dict.fromkeys(entity.strip().upper() for entity in entities))

        end_year = q.end.year if q.end is not None else self._now_utc().year
        start_year = q.start.year if q.start is not None else end_year - 9

        rows: list[dict] = []
        for first_year in range(start_year, end_year + 1, self._years_per_request):
            last_year = min(first_year + self._years_per_request - 1, end_year)
            for idx in range(0, len(series_ids), self._chunk_size):
                chunk = series_ids[idx : idx + self._chunk_size]
                payload = self._call(chunk, first_year, last_year)
                asof_utc = self._asof_utc(q)
                status = payload.get("status", "REQUEST_SUCCEEDED")
                if status != "REQUEST_SUCCEEDED":
                    raise RuntimeError(f"BLS API request failed: {status}")
                for series in payload.get("Results", {}).get("series", []):
                    sid = str(series.get("seriesID", "")).strip().upper()
                    if sid not in chunk:
                        continue
                    for point in series.get("data", []):
                        date = self._month_end(str(point.get("year")), str(point.get("period")))
                        if date is not None:
                            rows.append(
                                {
                                    "date": date,
                                    "entity_id": make_entity_id(sid),
                                    "value": pd.to_numeric(point.get("value"), errors="coerce"),
                                    "asof_utc": asof_utc,
                                }
                            )

        out = self._frame_from_records(rows, schema=schema)
        return self._finalize(
            out, q=replace(q, entities=[make_entity_id(sid) for sid in series_ids]), schema=schema
        )
