from __future__ import annotations

import io
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from alphaforge.data.query import Query

from .http import CachedHttpClient
from .registry_api import RegistryApiSourceBase
from .schema_helpers import single_value_schema


class ECBSDMXDataSource(RegistryApiSourceBase):
    name = "ecb_sdmx"
    TABLE = "ecb_sdmx_series"

    def __init__(
        self,
        *,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
        base_url: str = "https://data-api.ecb.europa.eu/service/data",
        registry_entries: list[dict] | None = None,
        registry_path: str | Path | None = None,
    ) -> None:
        super().__init__(http_client=http_client, cache_dir=cache_dir)
        self._base_url = base_url.rstrip("/")
        self._init_registry(
            "ecb_sdmx_series.yaml",
            registry_entries=registry_entries,
            registry_path=registry_path,
        )

    def schemas(self):
        return {
            self.TABLE: single_value_schema(self.TABLE, native_freq="M")
        }

    @staticmethod
    def _parse_period(x: str) -> pd.Timestamp | None:
        text = x.strip()
        subannual = re.fullmatch(r"(\d{4})-([QS])([1-4])", text)
        if subannual:
            month = int(subannual[3]) * (3 if subannual[2] == "Q" else 6)
            text = f"{subannual[1]}-{month:02d}"
        if re.fullmatch(r"\d{4}", text):
            text = f"{text}-12"
        if re.fullmatch(r"\d{4}-\d{2}", text):
            start = pd.to_datetime(text, format="%Y-%m", errors="coerce", utc=True)
            return start + pd.offsets.MonthEnd(0)
        week = re.fullmatch(r"(\d{4})-W(\d{2})", text)
        if week:
            try:
                return pd.Timestamp(date.fromisocalendar(int(week[1]), int(week[2]), 7), tz="UTC")
            except ValueError:
                return None
        return pd.to_datetime(text, errors="coerce", utc=True)

    @staticmethod
    def _format_period(bound: pd.Timestamp, frequency: str) -> str | None:
        if frequency == "Q":
            return f"{bound.year}-Q{bound.quarter}"
        if frequency == "S":
            return f"{bound.year}-S{(bound.month - 1) // 6 + 1}"
        if frequency == "W":
            year, week, _ = bound.isocalendar()
            return f"{year}-W{week:02d}"
        date_format = {"A": "%Y", "M": "%Y-%m", "D": "%Y-%m-%d"}.get(frequency)
        return bound.strftime(date_format) if date_format else None

    def _call(self, cfg: dict, q: Query) -> tuple[pd.DataFrame, pd.Timestamp]:
        flow_ref = str(cfg.get("flowRef"))
        key = str(cfg.get("key"))
        frequency = key.split(".")[0]
        params = dict(cfg.get("params", {}))
        params.setdefault("format", "csvdata")
        for name, bound in (("startPeriod", q.start), ("endPeriod", q.end)):
            if bound is not None:
                formatted = self._format_period(bound, frequency)
                if formatted is not None:
                    params[name] = formatted
        url = f"{self._base_url}/{flow_ref}/{key}?{urlencode(params, doseq=True)}"
        payload, retrieved_at = self._get_response(
            url=url,
            source="ecb_sdmx",
            artifact_name=f"{flow_ref}_{key.replace('.','_')}.csv",
        )
        text = payload.decode("utf-8-sig")
        if not text.strip():
            return pd.DataFrame(), retrieved_at
        frame = pd.read_csv(io.StringIO(text), dtype=str)
        frame.columns = [str(c).lower() for c in frame.columns]
        return frame, retrieved_at

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)
        schema = self._schema()

        rows = []
        for entity, cfg in self._iter_entity_configs(
            q,
            error_message="ECBSDMXDataSource requires q.entities registry keys",
        ):
            df, asof_utc = self._call(cfg, q)
            if "key" in df and df["key"].nunique() > 1:
                raise ValueError(f"ECB entity {entity!r} must select one series")
            period_col = (
                "time_period"
                if "time_period" in df.columns
                else ("period" if "period" in df.columns else None)
            )
            value_col = (
                "obs_value"
                if "obs_value" in df.columns
                else ("value" if "value" in df.columns else None)
            )
            if period_col is None or value_col is None:
                continue
            for _, row in df.iterrows():
                date = self._parse_period(str(row[period_col]))
                if date is None or pd.isna(date):
                    continue
                rows.append(
                    {
                        "date": date,
                        "entity_id": str(entity),
                        "value": pd.to_numeric(row[value_col], errors="coerce"),
                        "asof_utc": asof_utc,
                    }
                )

        out = self._frame_from_records(rows, schema=schema)
        return self._finalize(out, q=q, schema=schema)
