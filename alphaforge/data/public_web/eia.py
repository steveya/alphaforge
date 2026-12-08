from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from alphaforge.data.query import Query

from .http import CachedHttpClient
from .registry_api import RegistryApiSourceBase
from .schema_helpers import single_value_schema


class EIADataSource(RegistryApiSourceBase):
    name = "eia"
    TABLE = "eia_series"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
        base_url: str = "https://api.eia.gov/v2",
        registry_entries: list[dict] | None = None,
        registry_path: str | Path | None = None,
    ) -> None:
        super().__init__(http_client=http_client, cache_dir=cache_dir)
        self._api_key = api_key or os.getenv("EIA_API_KEY")
        self._base_url = base_url.rstrip("/")
        self._init_registry(
            "eia_series.yaml",
            registry_entries=registry_entries,
            registry_path=registry_path,
        )

    def schemas(self):
        return {
            self.TABLE: single_value_schema(self.TABLE)
        }

    def _call(self, config: dict, q: Query, *, value_column: str) -> list[tuple[dict, pd.Timestamp]]:
        route = str(config.get("route", ""))
        params = dict(config.get("params", {}))
        params.pop("data", None)
        params["data[]"] = value_column
        params["api_key"] = self._api_key
        frequency = str(params.get("frequency", ""))
        for bound in ("start", "end"):
            timestamp = getattr(q, bound)
            if timestamp is None:
                continue
            if frequency == "quarterly":
                params[bound] = f"{timestamp.year}-Q{timestamp.quarter}"
            else:
                date_format = {
                    "monthly": "%Y-%m", "annual": "%Y", "hourly": "%Y-%m-%dT%H"
                }.get(frequency, "%Y-%m-%d")
                params[bound] = timestamp.strftime(date_format)
        params.setdefault("sort[0][column]", "period")
        params.setdefault("sort[0][direction]", "asc")

        rows: list[tuple[dict, pd.Timestamp]] = []
        offset = int(params.get("offset", 0))
        while True:
            url = f"{self._base_url}/{route}/data/?{urlencode(params, doseq=True)}"
            payload, retrieved_at = self._get_response(
                url=url, source="eia", artifact_name=f"{route.replace('/','_')}.json"
            )
            response = json.loads(payload.decode("utf-8")).get("response")
            if not isinstance(response, dict):
                raise ValueError("EIA response is missing the data envelope")
            page = response.get("data", [])
            rows.extend((row, retrieved_at) for row in page)
            offset += len(page)
            total = response.get("total")
            if total is None or offset >= int(total):
                return rows
            if not page:
                raise ValueError("EIA pagination ended before all advertised rows were returned")
            params["offset"] = offset

    @staticmethod
    def _parse_date(value: str) -> pd.Timestamp | None:
        text = value.strip()
        quarter = re.fullmatch(r"(\d{4})-Q([1-4])", text)
        if quarter:
            text = f"{quarter[1]}-{int(quarter[2]) * 3:02d}"
        if re.fullmatch(r"\d{4}", text):
            text = f"{text}-12"
        if re.fullmatch(r"\d{4}-\d{2}", text):
            date = pd.to_datetime(text, format="%Y-%m", errors="coerce", utc=True)
            return date + pd.offsets.MonthEnd(0)
        return pd.to_datetime(text, errors="coerce", utc=True)

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)
        if not self._api_key:
            raise ValueError("EIA API key required via EIA_API_KEY or constructor arg")
        schema = self._schema()

        rows = []
        for entity, cfg in self._iter_entity_configs(
            q,
            error_message="EIADataSource requires q.entities registry keys",
        ):
            params = cfg.get("params", {})
            value_columns = params.get("data[]", params.get("data", ["value"]))
            if isinstance(value_columns, str):
                value_columns = [value_columns]
            if len(value_columns) != 1:
                raise ValueError(f"EIA entity {entity!r} must select one data column")
            value_column = value_columns[0]
            provider_rows = self._call(cfg, q, value_column=value_column)
            series = {row["series"] for row, _ in provider_rows if row.get("series") is not None}
            if len(series) > 1:
                raise ValueError(f"EIA entity {entity!r} must select one series")
            requested_series = params.get("facets[series][]")
            if isinstance(requested_series, str) and series - {requested_series}:
                raise ValueError(f"EIA returned a different series for entity {entity!r}")
            observed_dates: set[pd.Timestamp] = set()
            for row, asof_utc in provider_rows:
                date = self._parse_date(str(row.get("period", "")))
                if date is None or pd.isna(date):
                    continue
                if date in observed_dates:
                    raise ValueError(f"EIA entity {entity!r} has duplicate observation date {date}")
                observed_dates.add(date)
                rows.append(
                    {
                        "date": date,
                        "entity_id": str(entity),
                        "value": pd.to_numeric(row.get(value_column), errors="coerce"),
                        "asof_utc": asof_utc,
                    }
                )

        out = self._frame_from_records(rows, schema=schema)
        return self._finalize(out, q=q, schema=schema)
