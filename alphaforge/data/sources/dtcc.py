"""DTCC adapters over the low-level DTCC PPD raw loader.

`DTCCPPDSource` remains the provider-specific raw-loader implementation.
The adapter layer owns canonical `SourceAdapter` routing, cache/prefetch
behavior, and PIT transform wiring on top of that raw loader.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional, cast
from uuid import uuid4

import duckdb
import pandas as pd

from ..acquisition import AcquisitionManifest
from ..adapter import SourceAdapterBase
from ..cache_layer import CacheLayer, filter_observations, record_adapter_acquisition
from ..contracts import (
    DataFetchError,
    DatasetContract,
    FetchPolicy,
    UnsupportedOperationError,
    resolve_fetch_policy,
)
from ..public_web import dtcc_ppd
from ..public_web.dtcc_ppd import DTCCPPDSource
from ..query import Query
from ..source import DataSource
from ..transforms.dtcc_pit import dtcc_daily_to_pit_observations
from ..types import AcquisitionMetadata, CacheManifest, FetchFailure, FetchResult

_PARSER_VERSION = "dtcc-daily-pit:1"
_COLUMNS = ["series_key", "obs_date", "asof_utc", "value", "source"]

_DEFAULT_RAW_COLUMNS = (
    "trade_count",
    "notional_sum",
    "price_mean",
    "price_std",
    "notional_median",
    "trade_count_large",
    "dv01_proxy_sum",
)


def _cache_namespace(
    *, source_name: str, source: DataSource | None, source_kwargs: dict[str, Any],
    explicit: str | None,
    default_asset_codes: tuple[str, ...] | None = None,
) -> str | None:
    if explicit is not None:
        return explicit
    injected = source is not None or any(
        source_kwargs.get(key) is not None
        for key in ("http_client", "list_provider", "artifact_provider", "now_fn")
    )
    if injected:
        return None
    config = {
        "source": source_name,
        "api_base_url": source_kwargs.get("api_base_url", "https://pddata.dtcc.com/ppd/api").rstrip("/"),
        "jurisdiction": source_kwargs.get("jurisdiction", "CFTC").upper(),
        "source_mode": source_kwargs.get("source_mode", "auto"),
        "asset_codes": source_kwargs.get(
            "asset_codes", default_asset_codes or ("CO", "CR", "EQ", "FX", "IR")
        ),
    }
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return f"{source_name}:ppd:v2:{digest}"


def _build_dtcc_source(
    *,
    source: DataSource | None,
    source_kwargs: dict[str, Any],
    default_asset_codes: tuple[str, ...] | None = None,
) -> DataSource:
    if source is not None and source_kwargs:
        raise ValueError(
            "Pass either a preconfigured source or DTCCPPDSource keyword "
            "arguments, not both."
        )

    if source is not None:
        return source

    resolved_kwargs = dict(source_kwargs)
    if default_asset_codes is not None:
        resolved_kwargs.setdefault("asset_codes", default_asset_codes)
    source_factory = cast(Any, DTCCPPDSource)
    return source_factory(**resolved_kwargs)


class DTCCPPDAdapterBase(SourceAdapterBase):
    """Shared cache-aware adapter plumbing over `DTCCPPDSource`.

    Subclasses define the adapter-facing dataset contract and the PIT
    transform, while this base owns raw-loader fetch construction and cache
    lifecycle management.
    """

    source_name: str
    datasets: frozenset[str]
    raw_table = DTCCPPDSource.DAILY_TABLE
    raw_columns = _DEFAULT_RAW_COLUMNS

    def __init__(
        self,
        *,
        source: DataSource,
        cache_conn: Optional[duckdb.DuckDBPyConnection] = None,
        cache_namespace: str | None = None,
    ) -> None:
        self._source = source
        self._cache: CacheLayer | None = None
        if cache_conn is not None and cache_namespace is None:
            cache_conn = duckdb.connect()
            cache_namespace = f"{self.source_name}:instance:{uuid4().hex}"
        self.cache_namespace = cache_namespace
        self._acquisition_namespace = cache_namespace or f"{self.source_name}:instance:{uuid4().hex}"
        if cache_conn is not None and cache_namespace is not None:
            self._cache = CacheLayer(cache_conn, namespace=cache_namespace)

    def describe(self, dataset: str) -> DatasetContract:
        self._require_dataset(dataset)
        return DatasetContract(
            columns=frozenset(_COLUMNS), result_kind="revisions",
            availability_precision="timestamp", availability_basis="release", supports_asof=True,
            supports_prefetch=self._cache is not None,
            entity_discovery="cached" if self._cache is not None else "none",
        )

    def _result(
        self, query: Query, frame: pd.DataFrame, *, cached_at: datetime | None = None,
        cache_variant: str = "", acquired: bool = True, failures: tuple[FetchFailure, ...] = (),
        manifest: AcquisitionManifest | None = None,
    ) -> FetchResult:
        return FetchResult(
            data=self.describe(query.table)._project_result(filter_observations(frame, query), query),
            source=self.source_name,
            dataset=query.table, is_pit=True, cached_at=cached_at,
            result_kind="revisions", availability_precision="timestamp", availability_basis="release",
            requested_entities=tuple(query.entities) if query.entities is not None else None,
            failures=failures,
            acquisitions=(AcquisitionMetadata(
                start=query.start, end=query.end, asof=query.asof, cached_at=cached_at,
                cache_variant=cache_variant,
                cache_namespace=self.cache_namespace, manifest=manifest,
            ),) if acquired else (),
        )

    def _require_dataset(self, dataset: str) -> None:
        if dataset not in self.datasets:
            raise KeyError(
                f"{type(self).__name__} does not serve dataset '{dataset}'. "
                f"Available: {sorted(self.datasets)}"
            )

    def _raw_table_for_dataset(self, dataset: str) -> str:
        self._require_dataset(dataset)
        return self.raw_table

    def _raw_columns_for_dataset(self, dataset: str) -> tuple[str, ...]:
        self._require_dataset(dataset)
        return self.raw_columns

    def _raw_fetch(
        self,
        dataset: str,
        start: Optional[pd.Timestamp],
        end: Optional[pd.Timestamp],
        *,
        asof: pd.Timestamp | None = None,
        planning_time: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        query = Query(
            table=self._raw_table_for_dataset(dataset),
            columns=list(self._raw_columns_for_dataset(dataset)),
            start=start,
            end=end,
            asof=asof,
        )
        # Acquisitions on an adapter cache miss must fetch new provider bytes.
        # Injected legacy sources supply their own acquisition policy.
        native = self._native_source()
        if native is not None:
            return native.fetch(
                query, force=True, require_release_evidence=True, _planning_time=planning_time,
            )
        return self._source.fetch(query)

    def _native_source(self) -> DTCCPPDSource | None:
        source = self._source
        if isinstance(source, dtcc_ppd.DTCCPPDSource) and type(source).fetch is dtcc_ppd.DTCCPPDSource.fetch:
            return source
        return None

    def _planning_time(self) -> pd.Timestamp | None:
        source = self._native_source()
        return source._now_utc() if source is not None else None

    def _cache_variant(self, query: Query, planning_time: pd.Timestamp | None) -> str:
        if planning_time is None:
            return ""
        cutoff = query.asof.isoformat() if query.asof is not None else "latest"
        variant = f"daily-archive:v3:{cutoff}"
        if query.start is None:
            # The loader anchors its default week to the earlier of observation
            # end and the availability window. Similar end bounds can select
            # different weeks and therefore cannot necessarily share coverage.
            anchor = min(
                instant for instant in (planning_time, query.end, query.asof)
                if instant is not None
            )
            variant += f":default-week:{anchor.date()}"
        return variant

    def _to_pit(self, dataset: str, raw_df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def fetch(
        self,
        query: Query,
        *,
        max_staleness: Optional[timedelta] = None,
        policy: FetchPolicy | None = None,
    ) -> FetchResult:
        """Fetch DTCC data through the canonical adapter contract."""
        dataset = query.table
        self.describe(dataset).validate_query(query)
        resolved = resolve_fetch_policy(policy, max_staleness)
        if query.entities is not None and not query.entities:
            return self._result(query, pd.DataFrame(columns=_COLUMNS), acquired=False)
        planning_time = self._planning_time()
        variant = self._cache_variant(query, planning_time)
        if self._cache is not None:
            cached = self._cache.lookup_fetch_with_manifest(
                query=query, source=self.source_name, is_pit=True,
                policy=resolved, variant=variant,
            )
            if cached is not None:
                frame, cached_at, manifest = cached
                return self._result(
                    query, frame, cached_at=cached_at, cache_variant=variant, manifest=manifest,
                )

        try:
            if variant:
                raw_df = self._raw_fetch(
                    dataset, query.start, query.end, asof=query.asof, planning_time=planning_time,
                )
            else:
                raw_df = self._raw_fetch(dataset, query.start, query.end)
        except Exception as exc:
            message = "Provider acquisition failed"
            if not resolved.allow_partial:
                raise DataFetchError(self.source_name, dataset, message) from exc
            return self._result(
                query, pd.DataFrame(columns=_COLUMNS), acquired=False,
                failures=(FetchFailure(None, message, type(exc).__name__),),
            )
        acquired_at = pd.Timestamp.now(tz="UTC")
        pit_df = filter_observations(
            self._to_pit(dataset, raw_df), replace(query, entities=None, asof=None)
        )
        coverage = replace(query, entities=None, asof=query.asof if variant else None)
        manifest = self._record_acquisition(pit_df, coverage, variant, acquired_at)
        return self._result(query, pit_df, cache_variant=variant, manifest=manifest)

    def _record_acquisition(
        self, frame: pd.DataFrame, query: Query, variant: str, acquired_at: pd.Timestamp,
    ) -> AcquisitionManifest:
        return record_adapter_acquisition(
            frame, query=query, source=self.source_name, namespace=self._acquisition_namespace,
            contract=self.describe(query.table), parser_version=_PARSER_VERSION,
            acquired_at=acquired_at, cache=self._cache, variant=variant,
            units=(("trade_count", "count"),),
        )

    def prefetch(
        self,
        dataset: str,
        asof_range: tuple[date, date] | None = None,
    ) -> CacheManifest:
        """Bulk fetch and cache all rows for an adapter dataset."""
        self._require_dataset(dataset)
        if self._cache is None:
            raise UnsupportedOperationError(f"{self.source_name} prefetch requires a configured cache")
        coverage = Query(
            dataset, columns=[],
            start=pd.Timestamp(asof_range[0]) if asof_range else None,
            end=pd.Timestamp(asof_range[1]) if asof_range else None,
        )

        planning_time = self._planning_time()
        try:
            if planning_time is None:
                raw_df = self._raw_fetch(dataset, coverage.start, coverage.end)
            else:
                raw_df = self._raw_fetch(dataset, coverage.start, coverage.end, planning_time=planning_time)
        except Exception as exc:
            raise DataFetchError(self.source_name, dataset, "Provider acquisition failed") from exc
        acquired_at = pd.Timestamp.now(tz="UTC")
        pit_df = filter_observations(self._to_pit(dataset, raw_df), coverage)

        if self._cache is not None:
            self._record_acquisition(
                pit_df, coverage, self._cache_variant(coverage, planning_time), acquired_at,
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
        """List cached entity keys for a DTCC adapter dataset."""
        self._require_dataset(dataset)
        if self._cache is None:
            raise UnsupportedOperationError(
                f"{self.source_name} entity discovery requires a configured cache"
            )
        manifest = self._cache.get_manifest(dataset=dataset, source=self.source_name)
        if manifest is not None:
            return manifest.entity_keys
        return []


class DTCCAdapter(DTCCPPDAdapterBase):
    """Built-in canonical adapter for the generic DTCC PPD dataset.

    Callers no longer need to inject a raw fetch function. By default this
    adapter constructs and owns a `DTCCPPDSource` instance internally.
    Tests and advanced callers may still inject a preconfigured raw source.
    """

    source_name = "dtcc"
    datasets = frozenset({"dtcc.ppd"})

    def __init__(
        self,
        *,
        source: DataSource | None = None,
        cache_conn: Optional[duckdb.DuckDBPyConnection] = None,
        cache_namespace: str | None = None,
        **source_kwargs: Any,
    ) -> None:
        namespace = _cache_namespace(
            source_name=self.source_name, source=source, source_kwargs=source_kwargs,
            explicit=cache_namespace,
        )
        resolved_source = _build_dtcc_source(
            source=source,
            source_kwargs=source_kwargs,
        )
        super().__init__(source=resolved_source, cache_conn=cache_conn, cache_namespace=namespace)

    def _to_pit(self, dataset: str, raw_df: pd.DataFrame) -> pd.DataFrame:
        self._require_dataset(dataset)
        return dtcc_daily_to_pit_observations(raw_df)


class _FilteredDTCCPPDAdapter(DTCCPPDAdapterBase):
    """Shared base for concrete DTCC product-family adapters."""

    key_prefix: str
    pit_source_name: str
    entity_prefix: str
    default_asset_codes: tuple[str, ...] | None = None

    def __init__(
        self,
        *,
        source: DataSource | None = None,
        cache_conn: Optional[duckdb.DuckDBPyConnection] = None,
        cache_namespace: str | None = None,
        **source_kwargs: Any,
    ) -> None:
        namespace = _cache_namespace(
            source_name=self.source_name, source=source, source_kwargs=source_kwargs,
            explicit=cache_namespace,
            default_asset_codes=self.default_asset_codes,
        )
        resolved_source = _build_dtcc_source(
            source=source,
            source_kwargs=source_kwargs,
            default_asset_codes=self.default_asset_codes,
        )
        super().__init__(source=resolved_source, cache_conn=cache_conn, cache_namespace=namespace)

    def _filter_raw_df(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        if raw_df.empty or "entity_id" not in raw_df.columns:
            return raw_df
        entity_ids = raw_df["entity_id"].astype(str)
        return raw_df[entity_ids.str.startswith(self.entity_prefix)].copy()

    def _to_pit(self, dataset: str, raw_df: pd.DataFrame) -> pd.DataFrame:
        self._require_dataset(dataset)
        filtered = self._filter_raw_df(raw_df)
        return dtcc_daily_to_pit_observations(
            filtered,
            key_prefix=self.key_prefix,
            source_name=self.pit_source_name,
        )


class DTCCFXAdapter(_FilteredDTCCPPDAdapter):
    """Canonical DTCC adapter for FX forwards and swaps."""

    source_name = "dtcc_fx"
    datasets = frozenset({"dtcc.fx"})
    key_prefix = "dtcc.fx."
    pit_source_name = "dtcc_ppd_fx"
    entity_prefix = "dtccppd.fx."
    default_asset_codes = ("FX",)


class DTCCIRSAdapter(_FilteredDTCCPPDAdapter):
    """Canonical DTCC adapter for interest rate swaps."""

    source_name = "dtcc_irs"
    datasets = frozenset({"dtcc.irs"})
    key_prefix = "dtcc.irs."
    pit_source_name = "dtcc_ppd_irs"
    entity_prefix = "dtccppd.rates.interest_rate_swap."
    default_asset_codes = ("IR",)
