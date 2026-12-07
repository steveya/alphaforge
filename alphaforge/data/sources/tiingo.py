"""TiingoAdapter — SourceAdapter for Tiingo EOD market data.

This adapter does not provide historical availability or revision vintages.
It fetches from the Tiingo REST API and caches results via CacheLayer.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

import duckdb
import pandas as pd
import requests

from ..adapter import SourceAdapterBase
from ..cache_layer import CacheLayer, filter_observations
from ..contracts import (
    DataFetchError,
    DatasetContract,
    FetchPolicy,
    UnsupportedOperationError,
    resolve_fetch_policy,
)
from ..query import Query
from ..types import AcquisitionMetadata, FetchFailure, FetchResult

_BASE_URL = "https://api.tiingo.com/tiingo/daily"
_COLUMNS = ["series_key", "obs_date", "open", "high", "low", "close", "volume"]

# Tiingo adjusted → canonical column mapping
_ADJ_MAP = {
    "adjOpen": "open",
    "adjHigh": "high",
    "adjLow": "low",
    "adjClose": "close",
    "adjVolume": "volume",
}


class TiingoAdapter(SourceAdapterBase):
    """Cache-aware adapter for Tiingo EOD market data.

    Parameters
    ----------
    api_key : str
        Tiingo API token.
    cache_conn : duckdb.DuckDBPyConnection | None
        DuckDB connection for caching. If None, no caching.
    use_adjusted : bool
        Use split/dividend-adjusted prices (default True).
    """

    source_name = "tiingo"
    datasets = frozenset({"market.ohlcv"})

    def __init__(
        self,
        api_key: str,
        cache_conn: Optional[duckdb.DuckDBPyConnection] = None,
        use_adjusted: bool = True,
        *,
        cache_namespace: str | None = None,
    ) -> None:
        self._api_key = api_key
        self._use_adjusted = use_adjusted
        self._cache: CacheLayer | None = None
        self.cache_namespace = (cache_namespace if cache_namespace is not None
                                else f"tiingo:daily:adjusted:{use_adjusted}")
        if cache_conn is not None:
            self._cache = CacheLayer(cache_conn, namespace=self.cache_namespace)

    def describe(self, dataset: str) -> DatasetContract:
        if dataset not in self.datasets:
            raise KeyError(f"TiingoAdapter does not serve dataset '{dataset}'.")
        return DatasetContract(
            columns=frozenset(_COLUMNS), result_kind="observations", requires_entities=True,
        )

    def fetch(
        self,
        query: Query,
        *,
        max_staleness: Optional[timedelta] = None,
        policy: FetchPolicy | None = None,
    ) -> FetchResult:
        """Fetch OHLCV for requested tickers. Cache-aware."""
        self.describe(query.table).validate_query(query)
        resolved = resolve_fetch_policy(policy, max_staleness)
        entities = list(query.entities or [])

        frames = []
        acquisitions = []
        failures = []

        for ticker in dict.fromkeys(entities):
            # Try cache first
            cached = self._cache_lookup(ticker, query, resolved)
            if cached is not None:
                df, cached_at = cached
                frames.append(df)
                acquisitions.append(AcquisitionMetadata(
                    entity=ticker, start=query.start, end=query.end, cached_at=cached_at,
                    cache_variant=f"adjusted:{self._use_adjusted}",
                    cache_namespace=self._cache.namespace if self._cache is not None else self.cache_namespace,
                ))
                continue

            # Fetch from API
            try:
                df = self._fetch_ticker(ticker, query.start, query.end)
            except DataFetchError as exc:
                if not resolved.allow_partial:
                    raise
                failures.append(FetchFailure(
                    ticker, "Provider acquisition failed", type(exc.__cause__ or exc).__name__,
                ))
                continue
            self._cache_store(ticker, df, query)
            frames.append(df)
            acquisitions.append(AcquisitionMetadata(
                entity=ticker, start=query.start, end=query.end,
                cache_variant=f"adjusted:{self._use_adjusted}",
                cache_namespace=self._cache.namespace if self._cache is not None else self.cache_namespace,
            ))

        if not frames:
            combined = pd.DataFrame(columns=_COLUMNS)
        else:
            combined = pd.concat(frames, ignore_index=True)
        combined = filter_observations(combined, query)

        # Filter to requested columns
        keep_cols = ["series_key", "obs_date"]
        for col in (query.columns or _COLUMNS):
            if col not in keep_cols:
                keep_cols.append(col)
        combined = combined[keep_cols]

        return FetchResult(
            data=combined,
            source=self.source_name,
            dataset=query.table,
            is_pit=False,
            cached_at=None, result_kind="observations",
            requested_entities=tuple(entities), failures=tuple(failures),
            acquisitions=tuple(acquisitions),
        )

    def list_entities(self, dataset: str) -> list[str]:
        """Ticker discovery is not implemented by this adapter."""
        self.describe(dataset)
        raise UnsupportedOperationError("tiingo does not support entity discovery")

    # ------------------------------------------------------------------
    # Internal: API fetch
    # ------------------------------------------------------------------

    def _fetch_ticker(
        self,
        ticker: str,
        start: Optional[pd.Timestamp],
        end: Optional[pd.Timestamp],
    ) -> pd.DataFrame:
        """Fetch a single ticker from Tiingo API."""
        params: dict = {
            "token": self._api_key,
            "format": "json",
            "resampleFreq": "daily",
        }
        if start is not None:
            params["startDate"] = start.strftime("%Y-%m-%d")
        if end is not None:
            params["endDate"] = end.strftime("%Y-%m-%d")

        url = f"{_BASE_URL}/{ticker}/prices"
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            raise DataFetchError(self.source_name, ticker, "Provider acquisition failed") from exc

        if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
            raise DataFetchError(self.source_name, ticker, "Expected a list of price records")
        if not data:
            return pd.DataFrame(columns=_COLUMNS)

        df = pd.DataFrame(data)
        price_columns = list(_ADJ_MAP) if self._use_adjusted else list(_ADJ_MAP.values())
        missing = {"date", *price_columns} - set(df.columns)
        if missing:
            raise DataFetchError(self.source_name, ticker, f"Missing price fields: {sorted(missing)}")
        try:
            dates = pd.to_datetime(df["date"], utc=True, format="mixed")
            prices = df[price_columns].apply(pd.to_numeric)
        except (TypeError, ValueError) as exc:
            raise DataFetchError(self.source_name, ticker, "Invalid price records") from exc
        if dates.isna().any() or prices.isna().any().any() or prices.isin([float("inf"), -float("inf")]).any().any():
            raise DataFetchError(self.source_name, ticker, "Invalid or missing bar date or price values")

        df = prices.rename(columns=_ADJ_MAP) if self._use_adjusted else prices
        df["obs_date"] = dates.dt.tz_localize(None).dt.normalize()
        df["series_key"] = ticker
        df = df[_COLUMNS].drop_duplicates()
        if df["obs_date"].duplicated().any():
            raise DataFetchError(self.source_name, ticker, "Conflicting prices for the same observation date")
        return df

    # ------------------------------------------------------------------
    # Internal: Cache
    # ------------------------------------------------------------------

    def _cache_lookup(
        self,
        ticker: str,
        query: Query,
        policy: FetchPolicy,
    ) -> Optional[tuple[pd.DataFrame, datetime]]:
        if self._cache is None:
            return None
        return self._cache.lookup_fetch(
            query=query,
            series_key=ticker,
            source=self.source_name,
            is_pit=False,
            variant=f"adjusted:{self._use_adjusted}",
            policy=policy,
        )

    def _cache_store(
        self, ticker: str, df: pd.DataFrame, query: Query
    ) -> None:
        if self._cache is None:
            return
        self._cache.store_fetch(
            df,
            query=query,
            source=self.source_name,
            is_pit=False,
            series_key=ticker,
            variant=f"adjusted:{self._use_adjusted}",
        )
