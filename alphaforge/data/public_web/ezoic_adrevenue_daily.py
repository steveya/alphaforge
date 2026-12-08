from __future__ import annotations

import json
import re
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd

from alphaforge.data.acquisition import (
    AcquisitionManifest,
    build_acquisition_manifest,
    configured_source_id,
)
from alphaforge.data.query import Query

from .http import CachedHttpClient, HttpAcquisition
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

    def _request(self) -> tuple[str, str]:
        if self._data_url:
            return self._data_url, artifact_name_from_url(self._data_url, "adrevenue.json")
        return self._page_url, artifact_name_from_url(self._page_url, "adrevenue.html")

    def _read_export(self) -> tuple[pd.DataFrame, HttpAcquisition | None]:
        url, artifact = self._request()
        payload, retrieved_at, receipt = self._get_response_with_receipt(
            url=url, source=self.name, artifact_name=artifact,
        )
        return self._parse_export(payload, retrieved_at), receipt

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)
        frame, _ = self._read_export()
        return self._finalize(frame, q=q, schema=self._schema(), sort_by=[])

    def fetch_with_manifest(self, q: Query) -> tuple[pd.DataFrame, AcquisitionManifest | None]:
        """Fetch rows with evidence about the entire response before filtering."""
        self._require_table(q)
        frame, receipt = self._read_export()
        manifest = self._manifest(frame, receipt) if receipt is not None else None
        return self._finalize(frame, q=q, schema=self._schema(), sort_by=[]), manifest

    def get_cached_manifest(self) -> AcquisitionManifest | None:
        """Read the current cached public export receipt without network access."""
        if not self._uses_builtin_cache():
            return None
        url, artifact = self._request()
        receipt = self._http.get_cached_response(url=url, source=self.name, artifact_name=artifact)
        if receipt is None:
            return None
        frame = self._parse_export(receipt.payload, pd.Timestamp(receipt.retrieved_at))
        return self._manifest(frame, receipt)

    def _uses_builtin_cache(self) -> bool:
        client = self._http
        return (
            getattr(client.get_bytes, "__func__", None) is CachedHttpClient._default_get_bytes
            and getattr(getattr(client, "get_response", None), "__func__", None)
            is CachedHttpClient._default_get_response
        )

    def _manifest(self, frame: pd.DataFrame, receipt: HttpAcquisition) -> AcquisitionManifest:
        url, _ = self._request()
        if sha256(receipt.payload).hexdigest() != receipt.sha256:
            raise ValueError("HTTP acquisition payload does not match its receipt")
        return build_acquisition_manifest(
            frame,
            source=self.name,
            query=Query(self.TABLE, []),
            configuration=configured_source_id("json" if self._data_url else "html", url),
            acquired_at=pd.Timestamp(receipt.retrieved_at),
            payload_sha256=receipt.sha256,
            acquisition_id=receipt.acquisition_id,
            payload_kind="http_response",
            parser_version="ezoic-export:1",
            result_kind="snapshot",
            availability_basis="snapshot",
            availability_precision="timestamp",
            units=(("value", "index"),),
            retention="replaceable_cache" if self._uses_builtin_cache() else "none",
            obs_col="date",
            entity_col="entity_id",
        )

    def _parse_export(self, payload: bytes, retrieved_at: pd.Timestamp) -> pd.DataFrame:
        if self._data_url:
            parsed = json.loads(payload.decode())
            if isinstance(parsed, dict):
                records = self._coerce_records(parsed.get("data")) or self._coerce_records(parsed.get("series"))
            else:
                records = self._coerce_records(parsed)
        else:
            records = self._extract_records_from_html(payload.decode(errors="ignore"))
        if not records:
            return self._empty_frame(self._schema())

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
        return out
