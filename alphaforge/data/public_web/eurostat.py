from __future__ import annotations

import io
import json
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from alphaforge.data.query import Query

from .http import CachedHttpClient
from .registry_api import RegistryApiSourceBase
from .schema_helpers import single_value_schema


class EurostatDataSource(RegistryApiSourceBase):
    name = "eurostat"
    TABLE = "eurostat_series"

    def __init__(
        self,
        *,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
        base_url: str = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data",
        registry_entries: list[dict] | None = None,
        registry_path: str | Path | None = None,
    ) -> None:
        super().__init__(http_client=http_client, cache_dir=cache_dir)
        self._base_url = base_url.rstrip("/")
        self._init_registry(
            "eurostat_series.yaml",
            registry_entries=registry_entries,
            registry_path=registry_path,
        )

    def schemas(self):
        return {
            self.TABLE: single_value_schema(self.TABLE, native_freq="M")
        }

    @staticmethod
    def _parse_period(period: str) -> pd.Timestamp | None:
        txt = (
            str(period).replace("M", "-")
            if "M" in str(period) and "-" not in str(period)
            else str(period)
        )
        try:
            if len(txt) == 7 and txt[4] == "-":
                year = int(txt[:4])
                month = int(txt[5:7])
                return pd.Timestamp(
                    year=year, month=month, day=1, tz="UTC"
                ) + pd.offsets.MonthEnd(0)
            return pd.to_datetime(txt, utc=True, errors="coerce")
        except Exception:
            return None

    def _call(self, cfg: dict) -> tuple[pd.DataFrame, pd.Timestamp]:
        dataset = str(cfg.get("dataset"))
        filters = dict(cfg.get("filters", {}))
        params = {**filters}
        url = f"{self._base_url}/{dataset}?{urlencode(params, doseq=True)}"
        payload, retrieved_at = self._get_response(
            url=url, source="eurostat", artifact_name=f"{dataset}.json"
        )
        text = payload.decode("utf-8-sig")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            if not text.strip():
                return pd.DataFrame(), retrieved_at
            frame = pd.read_csv(io.StringIO(text))
            frame.columns = [str(c).lower() for c in frame.columns]
            return frame, retrieved_at

        return self._json_stat_frame(parsed), retrieved_at

    @staticmethod
    def _json_stat_frame(payload: dict) -> pd.DataFrame:
        if payload.get("error"):
            raise ValueError("Eurostat returned an API error")
        values = payload.get("value", {})
        observations = values.items() if isinstance(values, dict) else enumerate(values)
        category = payload.get("dimension", {}).get("time", {}).get("category", {})
        time_index = category.get("index")
        if time_index is None:
            # Keep accepting the legacy representation with period labels keyed by row.
            labels = category.get("label", {})
            return pd.DataFrame(
                [(labels.get(str(key), str(key)), value) for key, value in observations],
                columns=["period", "value"],
            )
        if not values:
            return pd.DataFrame(columns=["period", "value"])

        dimensions = payload["id"]
        sizes = payload["size"]
        if any(size != 1 for name, size in zip(dimensions, sizes, strict=True) if name != "time"):
            raise ValueError("Eurostat registry filters must select one series")
        # Every non-time dimension is a singleton, so the cube index is the time index.
        periods = (
            {position: period for period, position in time_index.items()}
            if isinstance(time_index, dict)
            else dict(enumerate(time_index))
        )
        return pd.DataFrame(
            [(periods[int(key)], value) for key, value in observations if value is not None],
            columns=["period", "value"],
        )

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)
        schema = self._schema()

        rows = []
        for entity, cfg in self._iter_entity_configs(
            q,
            error_message="EurostatDataSource requires q.entities registry keys",
        ):
            df, asof_utc = self._call(cfg)
            period_col = (
                "period"
                if "period" in df.columns
                else ("time" if "time" in df.columns else None)
            )
            value_col = (
                "value"
                if "value" in df.columns
                else ("obs_value" if "obs_value" in df.columns else None)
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
