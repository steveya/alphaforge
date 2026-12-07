from __future__ import annotations

import io
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from alphaforge.data.query import Query
from alphaforge.data.schema import TableSchema

from .archive import discover_archive_links, read_zip_members
from .base import PublicWebSourceBase
from .http import CachedHttpClient
from .utils import make_entity_id


class ANPFuelPricesDataSource(PublicWebSourceBase):
    name = "anp_fuel_prices"
    TABLE = "anp_fuel_prices_weekly"

    def __init__(
        self,
        *,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
        landing_url: str = "https://dados.gov.br/dados/conjuntos-dados/serie-historica-de-precos-de-combustiveis-e-de-glp",
        mode: str = "latest_only",
    ) -> None:
        super().__init__(http_client=http_client, cache_dir=cache_dir)
        self._landing_url = landing_url
        self._mode = mode

    def schemas(self) -> dict[str, TableSchema]:
        return {
            self.TABLE: TableSchema(
                name=self.TABLE,
                required_columns=["value"],
                canonical_columns=["value", "product", "geo_level", "geo_code"],
                entity_column="entity_id",
                time_column="date",
                native_freq="W",
            )
        }

    def _discover_links(self) -> list[str]:
        payload = self._http.get_bytes(
            url=self._landing_url, source="anp_fuel", artifact_name="landing.html"
        )
        links = discover_archive_links(
            payload.decode(errors="replace"), base_url=self._landing_url, suffixes=(".csv", ".zip")
        )
        if self._mode == "latest_only" and links:
            return [links[-1]]
        return links

    @staticmethod
    def _read_payload(url: str, payload: bytes) -> list[pd.DataFrame]:
        if urlparse(url).path.lower().endswith(".zip"):
            members = [data for _, data in read_zip_members(payload, suffixes=(".csv",))]
        else:
            members = [payload]
        frames = []
        for data in members:
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = data.decode("cp1252")
            frames.append(pd.read_csv(io.StringIO(text), sep=None, engine="python"))
        return frames

    @staticmethod
    def _normalize_prices(frame: pd.DataFrame, available_at: pd.Timestamp) -> pd.DataFrame:
        frame.columns = [
            unicodedata.normalize("NFKD", str(column)).encode("ascii", "ignore").decode().lower()
            for column in frame.columns
        ]
        date_col = next((c for c in frame.columns if "data" in c), None)
        product_col = next((c for c in frame.columns if "produto" in c or "combust" in c), None)
        geo_col = next(
            (c for c in frame.columns if "estado" in c or "uf" in c or "municipio" in c),
            None,
        )
        value_col = next((c for c in frame.columns if "preco" in c and "medio" in c), None)
        if value_col is None:
            return pd.DataFrame()

        out = pd.DataFrame(index=frame.index)
        out["date"] = (
            pd.to_datetime(
                frame[date_col], format="mixed", dayfirst=True, errors="coerce", utc=True
            ).dt.normalize()
            if date_col
            else available_at.normalize()
        )
        out["product"] = (
            frame[product_col].fillna("UNKNOWN").astype(str).str.upper() if product_col else "UNKNOWN"
        )
        out["geo_level"] = "STATE"
        out["geo_code"] = frame[geo_col].fillna("BR").astype(str).str.upper() if geo_col else "BR"
        values = frame[value_col].astype(str).str.strip()
        decimal_comma = values.str.contains(r",\d+$", na=False)
        values.loc[decimal_comma] = (
            values.loc[decimal_comma].str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
        )
        out["value"] = pd.to_numeric(values, errors="coerce")
        out["entity_id"] = [
            make_entity_id("anp_fuel", product, geo_level, geo_code)
            for product, geo_level, geo_code in zip(out["product"], out["geo_level"], out["geo_code"])
        ]
        out["asof_utc"] = available_at
        return out.dropna(subset=["date"])

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)
        schema = self._schema()
        rows = []
        for link in self._discover_links():
            payload = self._http.get_bytes(
                url=link, source="anp_fuel", artifact_name=Path(urlparse(link).path).name
            )
            available_at = self._now_utc()
            for frame in self._read_payload(link, payload):
                normalized = self._normalize_prices(frame, available_at)
                if not normalized.empty:
                    rows.append(normalized)
        out = pd.concat(rows, ignore_index=True) if rows else self._empty_frame(schema)
        return self._finalize(out, q=q, schema=schema)
