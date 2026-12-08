"""Federal Reserve Board three-factor term-structure benchmark loader."""

from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd

from alphaforge.data.query import Query

from .base import PublicWebSourceBase
from .http import CachedHttpClient
from .schema_helpers import table_schema
from .utils import (
    bucket_tenor,
    ensure_date_utc,
    make_entity_id,
)


class FRBTermStructureBenchmarkSource(PublicWebSourceBase):
    """Federal Reserve Board Kim-Wright three-factor benchmark series."""

    name: str = "frb_term_structure"
    TABLE = "frb.term_structure"
    CSV_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200533.csv"

    _MNEMONIC_PATTERN = re.compile(
        r"^THREE(?P<family>FF|FY)(?P<term_premium>TP)?(?P<maturity>\d{2})00\.B$"
    )

    def __init__(
        self,
        *,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
        csv_url: str | None = None,
    ) -> None:
        super().__init__(http_client=http_client, cache_dir=cache_dir)
        self._csv_url = csv_url or self.CSV_URL

    def schemas(self):
        return {
            self.TABLE: table_schema(
                self.TABLE,
                required_columns=["value"],
                canonical_columns=["value", "mnemonic", "category", "maturity_years"],
                native_freq="B",
                time_semantics="point",
            )
        }

    @classmethod
    def _parse_mnemonic(cls, mnemonic: str) -> tuple[str, float] | None:
        match = cls._MNEMONIC_PATTERN.match(str(mnemonic).strip().upper())
        if match is None:
            return None

        family = match.group("family")
        is_term_premium = match.group("term_premium") is not None
        maturity_years = float(match.group("maturity"))

        if family == "FY":
            category = "yield_term_premium" if is_term_premium else "yield"
        else:
            category = "forward_term_premium" if is_term_premium else "forward_rate"
        return category, maturity_years

    def _load_raw(self) -> tuple[pd.DataFrame, pd.Timestamp]:
        payload, available_at = self._get_response(
            url=self._csv_url,
            source="frb_term_structure",
            artifact_name="feds200533.csv",
        )
        return pd.read_csv(io.BytesIO(payload)), available_at

    def _to_long(self, raw: pd.DataFrame, available_at: pd.Timestamp) -> pd.DataFrame:
        if raw.empty:
            return self._empty_frame(self._schema())

        date_column = raw.columns[0]
        long = raw.rename(columns={date_column: "date"}).melt(
            id_vars=["date"],
            var_name="mnemonic",
            value_name="value",
        )
        long["date"] = pd.to_datetime(
            long["date"], format="mixed", errors="coerce", dayfirst=True, utc=True
        )
        long["value"] = pd.to_numeric(long["value"], errors="coerce")
        long = long.dropna(subset=["date", "value"]).copy()

        parsed = long["mnemonic"].map(self._parse_mnemonic)
        long = long[parsed.notna()].copy()
        long["category"] = parsed.map(lambda item: item[0])
        long["maturity_years"] = parsed.map(lambda item: item[1])
        long["date"] = ensure_date_utc(long["date"])
        long["entity_id"] = [
            make_entity_id(
                "rates",
                "us",
                "frb",
                category,
                bucket_tenor(maturity),
            )
            for category, maturity in zip(long["category"], long["maturity_years"])
        ]
        long["asof_utc"] = available_at
        return long.sort_values(["date", "mnemonic"]).reset_index(drop=True)

    def fetch(self, q: Query) -> pd.DataFrame:
        self._require_table(q)

        raw, available_at = self._load_raw()
        long = self._to_long(raw, available_at)
        return self._finalize(long, q=q, schema=self._schema(), sort_by=["date", "mnemonic"])

    def fetch_wide(self, q: Query, *, category: str | None = None) -> pd.DataFrame:
        """Return one category as a date-by-maturity frame."""
        df = self.fetch(
            Query(
                table=q.table,
                columns=["value", "category", "maturity_years"],
                start=q.start,
                end=q.end,
                entities=q.entities,
                asof=q.asof,
            )
        )
        if category is not None:
            df = df[df["category"] == category]
        elif df["category"].nunique() > 1:
            raise ValueError("Select a category when more than one category is present")
        wide = df.pivot_table(
            index="date",
            columns="maturity_years",
            values="value",
            aggfunc="last",
        )
        return wide.sort_index()
