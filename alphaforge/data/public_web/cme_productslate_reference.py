from __future__ import annotations

from pathlib import Path

import pandas as pd

from alphaforge.data.query import Query

from .http import CachedHttpClient
from .schema_helpers import table_schema
from .tabular import (
    TabularDocumentSourceBase,
    resolved_text_series,
)
from .utils import make_entity_id


class CMEProductSlateSource(TabularDocumentSourceBase):
    name: str = "cme_productslate"

    TABLE = "cme.productslate.reference"
    URL = "https://www.cmegroup.com/CmeWS/mvc/ProductSlate/V1/Download.csv"

    def __init__(
        self,
        *,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
        csv_url: str | None = None,
    ) -> None:
        super().__init__(http_client=http_client, cache_dir=cache_dir)
        self._csv_url = csv_url or self.URL

    def schemas(self):
        return {
            self.TABLE: table_schema(
                self.TABLE,
                required_columns=[
                    "exchange",
                    "product_code",
                    "product_name",
                    "asset_class",
                    "sub_asset_class",
                ],
                canonical_columns=[
                    "exchange",
                    "product_code",
                    "product_name",
                    "asset_class",
                    "sub_asset_class",
                    "globex_symbol",
                    "clearing_code",
                    "mic",
                ],
                native_freq="D",
                time_semantics="point",
            )
        }

    def _download(self) -> tuple[pd.DataFrame, pd.Timestamp]:
        return self._read_csv_frame(
            url=self._csv_url,
            source="cme_productslate",
            artifact_name="productslate.csv",
            dtype=str,
        )

    def _build_entity_id(self, row: pd.Series) -> str:
        product_code = str(row.get("product_code") or "unk").lower()
        asset_class = str(row.get("asset_class") or "").lower()
        domain = (
            "rates" if "rate" in asset_class or "interest" in asset_class else "other"
        )
        instrument = "opt" if "option" in asset_class else "fut"
        return make_entity_id(domain, instrument, product_code, "cme")

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)

        schema = self._schema()
        raw, available_at = self._download()

        out = pd.DataFrame()
        out["exchange"] = resolved_text_series(
            raw,
            ["exchange"],
            default="",
        )
        out["product_code"] = resolved_text_series(
            raw,
            ["product_code", "product", "code"],
            default="",
        )
        out["product_name"] = resolved_text_series(
            raw,
            ["product_name", "name", "description"],
            default="",
        )

        out["asset_class"] = resolved_text_series(
            raw, ["asset_class", "assetclass", "asset"], default=""
        )
        out["sub_asset_class"] = resolved_text_series(
            raw, ["sub_asset_class", "subassetclass", "sub_asset"], default=""
        )

        for optional_col in ["globex_symbol", "clearing_code", "mic"]:
            out[optional_col] = resolved_text_series(raw, [optional_col], default="")

        out["date"] = available_at.normalize()
        out["asof_utc"] = available_at
        out["entity_id"] = out.apply(self._build_entity_id, axis=1)

        return self._finalize(out, q=q, schema=schema, sort_by=[])
