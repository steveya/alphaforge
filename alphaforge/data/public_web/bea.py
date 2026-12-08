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


class BEADataSource(RegistryApiSourceBase):
    name = "bea"
    TABLE = "bea_series"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
        api_url: str = "https://apps.bea.gov/api/data",
        registry_entries: list[dict] | None = None,
        registry_path: str | Path | None = None,
    ) -> None:
        super().__init__(http_client=http_client, cache_dir=cache_dir)
        self._api_key = api_key or os.getenv("BEA_API_KEY")
        self._api_url = api_url
        self._init_registry(
            "bea_series.yaml",
            registry_entries=registry_entries,
            registry_path=registry_path,
        )

    def schemas(self):
        return {
            self.TABLE: single_value_schema(self.TABLE, native_freq="M")
        }

    @staticmethod
    def _parse_period(period: str) -> pd.Timestamp | None:
        text = period.strip().upper()
        if re.fullmatch(r"\d{4}Q[1-4]", text):
            month = int(text[-1]) * 3
        elif re.fullmatch(r"\d{4}[M-]\d{1,2}(?:-\d{2})?", text):
            month = int(text[5:].split("-")[0])
        elif re.fullmatch(r"\d{4}", text):
            month = 12
        else:
            return None
        date = pd.to_datetime(f"{text[:4]}-{month:02d}", format="%Y-%m", errors="coerce", utc=True)
        return date + pd.offsets.MonthEnd(0) if pd.notna(date) else None

    def _call(self, params: dict) -> tuple[dict, pd.Timestamp]:
        query = {"UserID": self._api_key, "method": "GetData", **params}
        url = f"{self._api_url}?{urlencode(query, doseq=True)}"
        payload, retrieved_at = self._get_response(
            url=url, source="bea", artifact_name=f"{params.get('TableName','bea')}.json"
        )
        return json.loads(payload.decode("utf-8")), retrieved_at

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)
        if not self._api_key:
            raise ValueError("BEA API key required via BEA_API_KEY or constructor arg")
        schema = self._schema()

        rows = []
        for entity, config in self._iter_entity_configs(
            q,
            error_message="BEADataSource requires q.entities registry keys",
        ):
            params = dict(config.get("params", {}))
            line_number = config.get("line_number", params.pop("LineNumber", None))
            payload, asof_utc = self._call(params)
            result = payload.get("BEAAPI", {}).get("Results")
            if not isinstance(result, dict) or "Error" in result:
                raise ValueError("BEA request did not return observation data")
            data_rows = result.get("Data", [])
            has_line_numbers = any("LineNumber" in row for row in data_rows)
            for row in data_rows:
                if (
                    line_number is not None
                    and has_line_numbers
                    and str(row.get("LineNumber", "")).strip() != str(line_number).strip()
                ):
                    continue
                date = self._parse_period(str(row.get("TimePeriod", "")))
                if date is None:
                    continue
                rows.append(
                    {
                        "date": date,
                        "entity_id": str(entity),
                        "value": pd.to_numeric(
                            str(row.get("DataValue", "")).replace(",", ""),
                            errors="coerce",
                        ),
                        "asof_utc": asof_utc,
                    }
                )

        out = self._frame_from_records(rows, schema=schema)
        return self._finalize(out, q=q, schema=schema)
