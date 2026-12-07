"""CFTCAdapter — Bulk SourceAdapter for CFTC CoT data.

Fetches from CFTC CoT public-web sources, transforms with
``cot_to_pit_observations``, and caches the full bulk result. Subsequent
queries for individual series are served from cache.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Mapping, Optional
from uuid import uuid4

import duckdb
import pandas as pd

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
from ..transforms.cot_pit import cot_to_pit_observations
from ..types import AcquisitionMetadata, CacheManifest, FetchFailure, FetchResult

_COLUMNS = ["series_key", "obs_date", "asof_utc", "value", "source"]

_DATASET_SOURCE_NAMES = {
    "cot.tff": "cftc_cot",
    "cot.disagg": "cftc_cot_disagg",
}


class CFTCAdapter(SourceAdapterBase):
    """Cache-aware bulk adapter for CFTC Commitments of Traders data.

    Each dataset is fetched in bulk through a dataset-specific callable.
    The default backward-compatible constructor still accepts a single
    ``raw_fetcher`` for ``cot.tff``.
    """

    source_name = "cftc"
    datasets = frozenset({"cot.tff"})

    def __init__(
        self,
        raw_fetcher: Callable[[Optional[pd.Timestamp], Optional[pd.Timestamp]], pd.DataFrame]
        | None = None,
        *,
        raw_fetchers: Mapping[
            str, Callable[[Optional[pd.Timestamp], Optional[pd.Timestamp]], pd.DataFrame]
        ]
        | None = None,
        cache_conn: Optional[duckdb.DuckDBPyConnection] = None,
        cache_namespace: str | None = None,
    ) -> None:
        fetchers = dict(raw_fetchers or {})
        if raw_fetcher is not None:
            fetchers.setdefault("cot.tff", raw_fetcher)
        if not fetchers:
            raise ValueError("CFTCAdapter requires at least one dataset raw_fetcher")

        self._raw_fetchers = fetchers
        self._raw_fetcher = fetchers.get("cot.tff")
        self.datasets = frozenset(fetchers)
        self._cache: CacheLayer | None = None
        if cache_conn is not None and cache_namespace is None:
            cache_conn = duckdb.connect()
            cache_namespace = f"{self.source_name}:instance:{uuid4().hex}"
        self.cache_namespace = cache_namespace
        if cache_conn is not None and cache_namespace is not None:
            self._cache = CacheLayer(cache_conn, namespace=cache_namespace)

    def describe(self, dataset: str) -> DatasetContract:
        if dataset not in self.datasets:
            raise KeyError(f"CFTCAdapter does not serve dataset '{dataset}'.")
        return DatasetContract(
            columns=frozenset(_COLUMNS), result_kind="revisions",
            availability_precision="date", availability_basis="release", supports_asof=True,
            supports_prefetch=self._cache is not None,
            entity_discovery="cached" if self._cache is not None else "none",
        )

    def _result(
        self, query: Query, frame: pd.DataFrame, *, cached_at: datetime | None = None,
        acquired: bool = True, failures: tuple[FetchFailure, ...] = (),
    ) -> FetchResult:
        frame = filter_observations(frame, query, availability_precision="date")
        return FetchResult(
            data=self.describe(query.table)._project_result(frame, query),
            source=self.source_name,
            dataset=query.table, is_pit=True, cached_at=cached_at,
            result_kind="revisions", availability_precision="date", availability_basis="release",
            requested_entities=tuple(query.entities) if query.entities is not None else None,
            failures=failures,
            acquisitions=(AcquisitionMetadata(
                start=query.start, end=query.end, asof=query.asof, cached_at=cached_at,
                cache_namespace=self._cache.namespace if self._cache is not None else self.cache_namespace,
            ),) if acquired else (),
        )

    def _raw_fetch(
        self,
        dataset: str,
        start: Optional[pd.Timestamp],
        end: Optional[pd.Timestamp],
    ) -> pd.DataFrame:
        if dataset == "cot.tff" and self._raw_fetcher is not None:
            return self._raw_fetcher(start, end)
        if dataset not in self._raw_fetchers:
            raise KeyError(
                f"CFTCAdapter has no raw fetcher for dataset '{dataset}'. "
                f"Available: {sorted(self._raw_fetchers)}"
            )
        return self._raw_fetchers[dataset](start, end)

    def _to_pit(self, dataset: str, raw_df: pd.DataFrame) -> pd.DataFrame:
        return cot_to_pit_observations(
            raw_df,
            key_prefix=f"cftc.{dataset}.",
            source_name=_DATASET_SOURCE_NAMES.get(dataset, "cftc_cot"),
        )

    def fetch(
        self,
        query: Query,
        *,
        max_staleness: Optional[timedelta] = None,
        policy: FetchPolicy | None = None,
    ) -> FetchResult:
        """Fetch CoT data. First call triggers bulk fetch; subsequent use cache."""
        dataset = query.table
        self.describe(dataset).validate_query(query)
        resolved = resolve_fetch_policy(policy, max_staleness)
        if query.entities is not None and not query.entities:
            return self._result(query, pd.DataFrame(columns=_COLUMNS), acquired=False)
        if self._cache is not None:
            cached = self._cache.lookup_fetch(
                query=query, source=self.source_name, is_pit=True,
                policy=resolved,
            )
            if cached is not None:
                frame, cached_at = cached
                return self._result(query, frame, cached_at=cached_at)

        # Cache miss — bulk fetch + transform
        # The raw loader's date is publication time; canonical bounds describe
        # obs_date, which cot_to_pit_observations shifts back three weekdays.
        lag = pd.offsets.BDay(3)
        try:
            raw_df = self._raw_fetch(
                dataset,
                query.start + lag if query.start is not None else None,
                query.end + lag if query.end is not None else None,
            )
        except Exception as exc:
            message = "Provider acquisition failed"
            if not resolved.allow_partial:
                raise DataFetchError(self.source_name, dataset, message) from exc
            return self._result(
                query, pd.DataFrame(columns=_COLUMNS), acquired=False,
                failures=(FetchFailure(None, message, type(exc).__name__),),
            )
        pit_df = filter_observations(
            self._to_pit(dataset, raw_df), replace(query, entities=None, asof=None)
        )

        # Cache the full result
        if self._cache is not None:
            self._cache.store_fetch(
                pit_df,
                query=query,
                source=self.source_name,
                is_pit=True,
            )

        return self._result(query, pit_df)

    def prefetch(
        self,
        dataset: str,
        asof_range: tuple[date, date] | None = None,
    ) -> CacheManifest:
        """Bulk fetch and cache all CoT data."""
        self.describe(dataset)
        if self._cache is None:
            raise UnsupportedOperationError("cftc prefetch requires a configured cache")
        start = pd.Timestamp(asof_range[0], tz="UTC") if asof_range else None
        end = pd.Timestamp(asof_range[1], tz="UTC") if asof_range else None
        # Keep prefetch's publication interval and record its observation span.
        coverage = Query(
            dataset, columns=[],
            start=start - pd.offsets.BDay(3) if start is not None else None,
            end=end - pd.offsets.BDay(3) if end is not None else None,
        )

        try:
            raw_df = self._raw_fetch(dataset, start, end)
        except Exception as exc:
            raise DataFetchError(self.source_name, dataset, "Provider acquisition failed") from exc
        pit_df = filter_observations(self._to_pit(dataset, raw_df), coverage)

        if self._cache is not None:
            self._cache.store_fetch(
                pit_df,
                query=coverage,
                source=self.source_name,
                is_pit=True,
            )
            manifest = self._cache.get_manifest(dataset=dataset, source=self.source_name)
            if manifest is not None:
                return manifest

        return CacheManifest(
            dataset=dataset,
            source=self.source_name,
            entity_keys=sorted(pit_df["series_key"].unique().tolist()) if not pit_df.empty else [],
            asof_range=asof_range or (date.min, date.min),
            populated_at=datetime.now(timezone.utc),
            row_count=len(pit_df),
        )

    def list_entities(self, dataset: str) -> list[str]:
        """List keys discovered in this configured cache."""
        self.describe(dataset)
        if self._cache is None:
            raise UnsupportedOperationError("cftc entity discovery requires a configured cache")
        manifest = self._cache.get_manifest(dataset=dataset, source=self.source_name)
        if manifest is not None:
            return manifest.entity_keys
        return []
