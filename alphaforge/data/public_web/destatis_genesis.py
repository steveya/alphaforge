from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from alphaforge.data.query import Query

from .http import CachedHttpClient
from .parsing import parse_zip_csv_bytes
from .registry_api import RegistryApiSourceBase
from .schema_helpers import single_value_schema


class DestatisGenesisDataSource(RegistryApiSourceBase):
    name = "destatis_genesis"
    TABLE = "destatis_series"

    def __init__(
        self,
        *,
        user: str | None = None,
        password: str | None = None,
        api_key: str | None = None,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
        base_url: str = "https://genesis.destatis.de/genesisWS/rest/2020",
        registry_entries: list[dict] | None = None,
        registry_path: str | Path | None = None,
    ) -> None:
        super().__init__(http_client=http_client, cache_dir=cache_dir)
        self._user = user or os.getenv("DESTATIS_GENESIS_USER")
        self._password = password or os.getenv("DESTATIS_GENESIS_PASS")
        self._api_key = api_key or os.getenv("DESTATIS_GENESIS_KEY")
        self._base_url = base_url.rstrip("/")
        self._init_registry(
            "destatis_series.yaml",
            registry_entries=registry_entries,
            registry_path=registry_path,
        )

    def schemas(self):
        return {
            self.TABLE: single_value_schema(self.TABLE, native_freq="M")
        }

    @staticmethod
    def _parse_period(period: str) -> pd.Timestamp | None:
        text = str(period).strip()
        if len(text) == 6 and text.isdigit():
            text = f"{text[:4]}-{text[4:]}"
        if len(text) == 7 and text[4] == "-":
            date = pd.to_datetime(text, format="%Y-%m", errors="coerce", utc=True)
            return date + pd.offsets.MonthEnd(0)
        return pd.to_datetime(text, errors="coerce", utc=True)

    def _call(self, cfg: dict) -> tuple[dict, pd.Timestamp]:
        params = dict(cfg.get("params", {}))
        params.setdefault("name", "data")
        params.setdefault("format", "json")
        if self._api_key:
            params["apikey"] = self._api_key
        if self._user:
            params["username"] = self._user
        if self._password:
            params["password"] = self._password
        params.setdefault("table", cfg.get("table_code", ""))
        url = f"{self._base_url}/{params.pop('name')}?{urlencode(params, doseq=True)}"
        payload, retrieved_at = self._get_response(
            url=url,
            source="destatis",
            artifact_name=f"{cfg.get('table_code','table')}.json",
        )
        return json.loads(payload.decode("utf-8", errors="ignore")), retrieved_at

    def _tablefile(self, cfg: dict, q: Query) -> tuple[list[dict], pd.Timestamp]:
        table = cfg["table_code"]
        username = self._api_key or self._user
        if username is None or (not self._api_key and self._password is None):
            raise ValueError("Destatis tablefile requires an API token or username and password")
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "username": username,
            "password": "" if self._api_key else self._password or "",
        }
        params = {
            "language": "de",
            **cfg.get("params", {}),
            "name": table,
            "format": "ffcsv",
            "compress": "true",
        }
        if q.start is not None:
            params["startyear"] = q.start.year
        if q.end is not None:
            params["endyear"] = q.end.year
        payload, retrieved_at = self._get_response(
            url=f"{self._base_url}/data/tablefile",
            source="destatis",
            artifact_name=f"{table}.zip",
            data=urlencode(params, doseq=True).encode(),
            headers=headers,
        )
        if payload.lstrip().startswith(b"{"):
            status = json.loads(payload.decode("utf-8")).get("Status", {})
            code = status.get("Code", "unknown") if isinstance(status, dict) else "unknown"
            raise ValueError(f"Destatis table {table} did not return data (status {code})")
        frame = parse_zip_csv_bytes(payload, sep=";", dtype=str, encoding="utf-8-sig")
        required = {"time", "value", "value_unit"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Destatis table {table} is missing flat-file columns")
        unit_pattern = cfg.get("value_unit_pattern")
        if unit_pattern:
            selected = frame["value_unit"].str.contains(unit_pattern, na=False)
            if len(frame) and not selected.any():
                raise ValueError(f"Destatis table {table} contains no matching index unit")
            frame = frame[selected]

        periods = frame["time"].str.strip()
        years = periods.str.fullmatch(r"\d{4}", na=False)
        months = pd.Series(pd.NA, index=frame.index, dtype="string")
        for column in frame.columns:
            if not re.fullmatch(r"(\d+_variable_code|variable_code_\d+)", column):
                continue
            month_column = column.replace("variable_code", "variable_attribute_code")
            if month_column in frame:
                months = months.fillna(
                    frame[month_column].str.extract(r"(\d{2})$", expand=False)
                    .where(frame[column].eq("MONAT"))
                )
        periods = periods.mask(years, periods + "-" + months)
        if len(frame) and periods.isna().all():
            raise ValueError(f"Destatis table {table} does not identify monthly observation dates")
        if periods.dropna().duplicated().any():
            raise ValueError(f"Destatis table {table} must select one value per month")
        records = pd.DataFrame({"time": periods, "value": frame["value"]}).to_dict("records")
        return records, retrieved_at

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)
        schema = self._schema()

        rows = []
        for entity, cfg in self._iter_entity_configs(
            q,
            error_message="DestatisGenesisDataSource requires q.entities registry keys",
        ):
            if cfg.get("endpoint") == "data/tablefile":
                values, asof_utc = self._tablefile(cfg, q)
            else:
                payload, asof_utc = self._call(cfg)
                values = payload.get("Object", {}).get("Value", []) or payload.get("value", [])
            for row in values:
                period = row.get("time") or row.get("Zeit") or row.get("period")
                date = self._parse_period(str(period))
                if date is None or pd.isna(date):
                    continue
                value = row.get("value")
                if value is None or value == "":
                    value = row.get("Wert")
                rows.append(
                    {
                        "date": date,
                        "entity_id": str(entity),
                        "value": pd.to_numeric(str(value).replace(",", "."), errors="coerce"),
                        "asof_utc": asof_utc,
                    }
                )

        out = self._frame_from_records(rows, schema=schema)
        return self._finalize(out, q=q, schema=schema)
