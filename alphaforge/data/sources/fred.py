"""FREDSourceAdapter — SourceAdapter wrapping FREDALFREDAdapter for PIT macro data.

Wraps the existing ``FREDALFREDAdapter`` (which fetches from the FRED API
with realtime_start/realtime_end) and presents it through the unified
``SourceAdapter`` interface with cache-layer integration.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Optional

import duckdb
import pandas as pd

from ...pit.adapters.fred import FREDALFREDAdapter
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

_COLUMNS = ["series_key", "obs_date", "asof_utc", "value"]


class FREDSourceAdapter(SourceAdapterBase):
    """Cache-aware adapter for FRED/ALFRED macro data (PIT).

    Parameters
    ----------
    api_key : str
        FRED API key.
    cache_conn : duckdb.DuckDBPyConnection | None
        DuckDB connection for caching. If None, no caching.
    datasets : frozenset[str] | None
        Override the default dataset set.
    """

    source_name = "fred"
    datasets = frozenset({"macro.fred"})

    def __init__(
        self,
        api_key: str,
        cache_conn: Optional[duckdb.DuckDBPyConnection] = None,
        datasets: Optional[frozenset[str]] = None,
        *,
        cache_namespace: str | None = None,
    ) -> None:
        self._fred = FREDALFREDAdapter(api_key=api_key)
        self._cache: CacheLayer | None = None
        self.cache_namespace = cache_namespace if cache_namespace is not None else "fred:api:v1"
        if cache_conn is not None:
            self._cache = CacheLayer(cache_conn, namespace=self.cache_namespace)
        if datasets is not None:
            self.datasets = datasets

    def describe(self, dataset: str) -> DatasetContract:
        if dataset not in self.datasets:
            raise KeyError(f"FREDSourceAdapter does not serve dataset '{dataset}'.")
        return DatasetContract(
            columns=frozenset(_COLUMNS), result_kind="snapshot",
            availability_precision="date", availability_basis="snapshot",
            supports_asof=True, requires_entities=True,
        )

    def fetch(
        self,
        query: Query,
        *,
        max_staleness: Optional[timedelta] = None,
        policy: FetchPolicy | None = None,
    ) -> FetchResult:
        """Fetch PIT macro data for requested series."""
        self.describe(query.table).validate_query(query)
        resolved = resolve_fetch_policy(policy, max_staleness)
        entities = list(query.entities or [])

        asof_date = query.asof.date() if query.asof is not None else datetime.now(timezone.utc).date()
        snapshot_query = replace(query, asof=pd.Timestamp(asof_date))

        frames = []
        acquisitions = []
        failures = []

        for series_id in dict.fromkeys(entities):
            # Try cache
            cached = self._cache_lookup(series_id, snapshot_query, resolved)
            if cached is not None:
                df, cached_at = cached
                frames.append(df)
                acquisitions.append(AcquisitionMetadata(
                    entity=series_id, start=query.start, end=query.end,
                    asof=snapshot_query.asof, cached_at=cached_at,
                    cache_variant=f"snapshot:{asof_date}",
                    cache_namespace=self._cache.namespace if self._cache is not None else self.cache_namespace,
                ))
                continue

            # Fetch from FRED API via legacy adapter
            try:
                observations = self._fred.fetch_asof(
                    series_id=series_id,
                    asof_date=asof_date,
                    start=query.start.date() if query.start is not None else None,
                    end=query.end.date() if query.end is not None else None,
                )
            except Exception as exc:
                message = "Provider acquisition failed"
                if not resolved.allow_partial:
                    raise DataFetchError(self.source_name, series_id, message) from exc
                failures.append(FetchFailure(series_id, message, type(exc).__name__))
                continue

            # Convert PITObservation list → DataFrame
            rows = []
            for obs in observations:
                rows.append(
                    {
                        "series_key": obs.series_key,
                        "obs_date": pd.Timestamp(obs.obs_date),
                        "asof_utc": pd.Timestamp(obs.asof_date),
                        "value": obs.value,
                    }
                )
            df = pd.DataFrame(rows, columns=_COLUMNS)
            frames.append(df)

            # Persist to cache
            self._cache_store(df, snapshot_query, series_id)
            acquisitions.append(AcquisitionMetadata(
                entity=series_id, start=query.start, end=query.end,
                asof=snapshot_query.asof, cache_variant=f"snapshot:{asof_date}",
                cache_namespace=self._cache.namespace if self._cache is not None else self.cache_namespace,
            ))

        if not frames:
            combined = pd.DataFrame(columns=_COLUMNS)
        else:
            combined = pd.concat(frames, ignore_index=True)
        # Parquet can widen second-resolution pandas timestamps. Use the same
        # date-label dtype for fresh snapshots and for existing cached payloads.
        for column in ("obs_date", "asof_utc"):
            dates = pd.to_datetime(combined[column], utc=True, format="mixed")
            combined[column] = dates.dt.tz_localize(None).astype("datetime64[us]")

        combined = filter_observations(combined, query, availability_precision="date")
        return FetchResult(
            data=self.describe(query.table)._project_result(combined, query),
            source=self.source_name,
            dataset=query.table,
            is_pit=True,
            cached_at=None,
            result_kind="snapshot", availability_precision="date",
            availability_basis="snapshot", snapshot_asof=snapshot_query.asof,
            requested_entities=tuple(entities), failures=tuple(failures),
            acquisitions=tuple(acquisitions),
        )

    def list_entities(self, dataset: str) -> list[str]:
        """Series discovery is not implemented by this adapter."""
        self.describe(dataset)
        raise UnsupportedOperationError("fred does not support entity discovery")

    # ------------------------------------------------------------------
    # Cache internals
    # ------------------------------------------------------------------

    def _cache_lookup(
        self,
        series_id: str,
        query: Query,
        policy: FetchPolicy,
    ) -> Optional[tuple[pd.DataFrame, datetime]]:
        if self._cache is None:
            return None
        return self._cache.lookup_fetch(
            query=query,
            series_key=series_id,
            source=self.source_name,
            is_pit=True,
            variant=f"snapshot:{query.asof.date() if query.asof is not None else ''}",
            policy=policy,
        )

    def _cache_store(self, df: pd.DataFrame, query: Query, series_id: str) -> None:
        if self._cache is None:
            return
        self._cache.store_fetch(
            df,
            query=query,
            source=self.source_name,
            is_pit=True,
            series_key=series_id,
            variant=f"snapshot:{query.asof.date() if query.asof is not None else ''}",
        )
