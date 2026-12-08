from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from alphaforge.data.query import Query

from .http import CachedHttpClient
from .schema_helpers import table_schema
from .tabular import TabularDocumentSourceBase, artifact_name_from_url, resolved_text_series
from .utils import coalesce_columns, ensure_date_utc, make_entity_id, to_float


class EzoicAdRevenueDailySource(TabularDocumentSourceBase):
    name: str = "ezoic_adrevenue_daily"
    TABLE = "ezoic.adrevenue.daily"
    URL = "https://adrevenueindex.ezoic.com/"

    def __init__(
        self,
        *,
        page_url: str | None = None,
        data_url: str | None = None,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self._page_url = page_url or self.URL
        self._data_url = data_url
        super().__init__(http_client=http_client, cache_dir=cache_dir)

    def schemas(self):
        return {
            self.TABLE: table_schema(
                self.TABLE,
                required_columns=["value"],
                canonical_columns=["value", "region", "category"],
                native_freq="D",
                time_semantics="point",
            )
        }

    @staticmethod
    def _coerce_records(payload: Any) -> list[dict[str, Any]]:
        if not isinstance(payload, list):
            return []
        return [row for row in payload if isinstance(row, dict)]

    def _extract_records_from_html(self, html: str) -> list[dict[str, Any]]:
        patterns = [
            r"window\.__INITIAL_DATA__\s*=\s*",
            r"\bseries\s*:\s*",
        ]
        decoder = json.JSONDecoder()
        for pattern in patterns:
            for match in re.finditer(pattern, html):
                try:
                    parsed, _ = decoder.raw_decode(html[match.end():])
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    records = self._coerce_records(parsed.get("series")) or self._coerce_records(
                        parsed.get("data")
                    )
                else:
                    records = self._coerce_records(parsed)
                if records:
                    return records
        return []

    def _load_records(self) -> tuple[list[dict[str, Any]], pd.Timestamp]:
        if self._data_url:
            payload, retrieved_at = self._get_response(
                url=self._data_url,
                source="ezoic_adrevenue_daily",
                artifact_name=artifact_name_from_url(self._data_url, "adrevenue.json"),
            )
            parsed = json.loads(payload.decode())
            if isinstance(parsed, dict):
                records = self._coerce_records(parsed.get("data")) or self._coerce_records(parsed.get("series"))
            else:
                records = self._coerce_records(parsed)
            return records, retrieved_at

        payload, retrieved_at = self._get_response(
            url=self._page_url,
            source="ezoic_adrevenue_daily",
            artifact_name=artifact_name_from_url(self._page_url, "adrevenue.html"),
        )
        html = payload.decode(errors="ignore")
        return self._extract_records_from_html(html), retrieved_at

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)

        records, retrieved_at = self._load_records()
        schema = self._schema()
        if not records:
            return self._empty_frame(schema)

        frame = pd.DataFrame(records)
        out = pd.DataFrame(index=frame.index)
        out["date"] = ensure_date_utc(coalesce_columns(frame, ["date", "day"]))
        out["value"] = to_float(coalesce_columns(frame, ["value", "index"]))
        out["region"] = resolved_text_series(frame, ["region"], default="global", case="lower")
        out["category"] = resolved_text_series(frame, ["category"], default="all", case="lower")
        out["asof_utc"] = retrieved_at
        out["entity_id"] = [
            make_entity_id("macro", "index", "adrevenue", region, "value", "ezoic")
            for region in out["region"]
        ]

        out = out.dropna(subset=["date"]).drop_duplicates()
        if out.duplicated(subset=["date", "entity_id"]).any():
            raise ValueError("Ezoic export contains conflicting records for the same date and region")
        return self._finalize(out, q=q, schema=schema, sort_by=[])
