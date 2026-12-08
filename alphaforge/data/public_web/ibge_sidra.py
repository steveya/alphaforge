from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote, urlencode

import pandas as pd

from alphaforge.data.query import Query

from .http import CachedHttpClient
from .registry_api import RegistryApiSourceBase
from .schema_helpers import single_value_schema


class IBGESidraDataSource(RegistryApiSourceBase):
    name = "ibge_sidra"
    TABLE = "ibge_sidra_series"

    def __init__(
        self,
        *,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
        base_url: str = "https://apisidra.ibge.gov.br/values",
        registry_entries: list[dict] | None = None,
        registry_path: str | Path | None = None,
    ) -> None:
        super().__init__(http_client=http_client, cache_dir=cache_dir)
        self._base_url = base_url.rstrip("/")
        self._init_registry(
            "ibge_sidra_series.yaml",
            registry_entries=registry_entries,
            registry_path=registry_path,
        )

    def schemas(self):
        return {
            self.TABLE: single_value_schema(self.TABLE, native_freq="M")
        }

    def _call(self, cfg: dict) -> tuple[list[dict], pd.Timestamp]:
        if "url" in cfg:
            url = str(cfg["url"])
        else:
            params = dict(cfg.get("params", {}))
            table = cfg.get("table", "")
            variable = cfg.get("variable", "")
            period = cfg.get("period", "all")
            level = params.pop("geo", "1")
            location = params.pop("location", "1" if str(level) == "1" else "all")
            path = f"/t/{table}/n{level}/{location}/v/{variable}/p/{period}"
            qs = urlencode(params, doseq=True)
            url = self._base_url + quote(path, safe="/,") + (f"?{qs}" if qs else "")
        payload, retrieved_at = self._get_response(
            url=url,
            source="ibge_sidra",
            artifact_name=f"{cfg.get('table','sidra')}.json",
        )
        parsed = json.loads(payload.decode("utf-8", errors="ignore"))
        if not isinstance(parsed, list):
            raise ValueError("SIDRA response did not return a list of observations")
        return parsed, retrieved_at

    @staticmethod
    def _parse_period(value: str) -> pd.Timestamp | None:
        text = str(value).strip()
        if len(text) == 6 and text.isdigit():
            text = f"{text[:4]}-{text[4:]}"
        if len(text) == 7 and text[4] == "-":
            date = pd.to_datetime(text, format="%Y-%m", errors="coerce", utc=True)
            return date + pd.offsets.MonthEnd(0)
        return pd.to_datetime(text, errors="coerce", utc=True)

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)
        schema = self._schema()

        rows = []
        for entity, cfg in self._iter_entity_configs(
            q,
            error_message="IBGESidraDataSource requires q.entities registry keys",
        ):
            data, asof_utc = self._call(cfg)
            for row in data:
                period = row.get("D3C") or row.get("Mês (Código)")
                value = row.get("V")
                if value is None or value == "":
                    value = row.get("Valor")
                date = self._parse_period(str(period))
                if date is None or pd.isna(date):
                    continue
                rows.append(
                    {
                        "date": date,
                        "entity_id": str(entity),
                        "value": pd.to_numeric(
                            str(value).replace(",", "."), errors="coerce"
                        ),
                        "asof_utc": asof_utc,
                    }
                )

        out = self._frame_from_records(rows, schema=schema)
        return self._finalize(out, q=q, schema=schema)
