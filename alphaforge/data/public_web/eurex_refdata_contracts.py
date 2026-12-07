from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from alphaforge.data.contracts import UnsupportedOperationError
from alphaforge.data.query import Query

from .base import PublicWebSourceBase
from .http import CachedHttpClient
from .schema_helpers import table_schema
from .tabular import resolved_text_series
from .utils import ensure_date_utc, first_existing, make_entity_id


class EurexRefdataContractsSource(PublicWebSourceBase):
    name: str = "eurex_refdata_contracts"
    TABLE = "eurex.refdata.contracts"

    def __init__(
        self,
        *,
        api_url: str | None = None,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        configured_url = os.getenv("EUREX_REFDATA_API_URL") if api_url is None else api_url
        self._api_url = configured_url.strip() if configured_url else None
        super().__init__(http_client=http_client, cache_dir=cache_dir)

    def schemas(self):
        return {
            self.TABLE: table_schema(
                self.TABLE,
                required_columns=[
                    "symbol",
                    "product_name",
                    "product_group",
                    "currency",
                    "expiry_date",
                ],
                canonical_columns=[
                    "symbol",
                    "product_name",
                    "product_group",
                    "currency",
                    "expiry_date",
                    "underlying",
                    "multiplier",
                    "tick_size",
                    "isin",
                ],
                native_freq="D",
                time_semantics="point",
            )
        }

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)

        if not self._api_url:
            raise UnsupportedOperationError(
                "Eurex contract reference data requires a normalized JSON export. "
                "Set EUREX_REFDATA_API_URL or pass api_url."
            )
        payload = self._http.get_bytes(
            url=self._api_url,
            source="eurex_refdata_contracts",
            artifact_name=Path(urlsplit(self._api_url).path).name or "refdata.json",
        )

        data = json.loads(payload)
        records = data.get("data") if isinstance(data, dict) else data
        if (
            (isinstance(data, dict) and data.get("errors"))
            or not isinstance(records, list)
            or any(not isinstance(record, dict) for record in records)
        ):
            raise ValueError("Eurex requires a normalized JSON export containing a list of contracts")
        frame = pd.DataFrame(records)

        schema = self._schema()
        if frame.empty:
            return self._empty_frame(schema, entity_col="entity_id")

        out = pd.DataFrame(index=frame.index)
        out["symbol"] = resolved_text_series(
            frame,
            ["symbol", "contract_symbol"],
            default="",
        )
        if out["symbol"].eq("").any():
            raise ValueError("Eurex export must include nonempty contract symbols")
        out["product_name"] = resolved_text_series(
            frame,
            ["product_name", "product"],
            default="",
        )
        out["product_group"] = resolved_text_series(
            frame,
            ["product_group", "group"],
            default="",
        )
        out["currency"] = resolved_text_series(
            frame, ["currency", "ccy"], default="", case="lower"
        )
        expiry_column = first_existing(frame, "expiry_date", "expiry", "maturity_date")
        expiry_dates = frame[expiry_column] if expiry_column else pd.Series(pd.NaT, index=frame.index)
        out["expiry_date"] = ensure_date_utc(
            expiry_dates
        )

        for col in ["underlying", "multiplier", "tick_size", "isin"]:
            src = first_existing(frame, col)
            out[col] = frame[src] if src else pd.NA

        snapshot = self._asof_utc(q)
        out["date"] = snapshot.normalize()
        out["asof_utc"] = snapshot

        out["entity_id"] = [
            make_entity_id(
                "rates",
                "fut",
                symbol,
                expiry.strftime("%Y%m") if pd.notna(expiry) else "unk",
                "eurex",
            )
            for symbol, expiry in zip(out["symbol"].str.lower(), out["expiry_date"])
        ]

        if out["entity_id"].duplicated().any():
            out = out.drop_duplicates()
            if out["entity_id"].duplicated().any():
                raise ValueError(
                    "Eurex export contains conflicting contracts for the same symbol and expiry month"
                )
        return self._finalize(out, q=q, schema=schema, sort_by=[])
