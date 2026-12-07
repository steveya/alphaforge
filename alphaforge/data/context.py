from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import TYPE_CHECKING, Mapping, Optional, Sequence, cast

import pandas as pd

from ..pit.accessor import PITAccessor
from ..store.duckdb_parquet import DuckDBParquetStore
from ..store.store import Store
from ..time.calendar import TradingCalendar
from .adapter import PolicyAwareSourceAdapter, SourceAdapterBase, _require_policy_keyword
from .contracts import DatasetContract, FetchPolicy, UnsupportedOperationError, resolve_fetch_policy
from .panel import PanelFrame
from .query import Query, VintageMode
from .source import DataSource
from .universe import EntityMetadata, Universe

if TYPE_CHECKING:
    from .adapter import SourceAdapter
    from .types import CacheManifest, FetchResult


@dataclass
class DataContext:
    """Runtime wiring for data sources, calendars, and optional PIT access.

    Parameters
    ----------
    sources : Mapping[str, DataSource]
        Legacy data source mapping kept for backward compatibility and
        raw-loader workflows.
    calendars : Mapping[str, TradingCalendar]
        Trading calendar lookup.
    store : Store
        Backing store for persistence.
    adapters : dict[str, SourceAdapter] | None
        Canonical public data-loading surface keyed by registration name.
        Positional ``from_adapters`` registration uses the provider source_name;
        ``named_adapters`` can register multiple configurations of one provider.
    default_sources : dict[str, str] | None
        Maps dataset → default source_name for canonical adapter routing
        (e.g. ``{"cot.tff": "cftc"}``).
    """

    sources: Mapping[str, DataSource]
    calendars: Mapping[str, TradingCalendar]
    store: Store | None
    universe: Optional[Universe] = None
    entity_meta: Optional[EntityMetadata] = None
    adapters: Optional[dict[str, "SourceAdapter"]] = field(default=None)
    default_sources: Optional[dict[str, str]] = field(default=None)
    pit: Optional[PITAccessor] = field(init=False, default=None)

    # Internal: reverse index dataset → list of source_names
    _dataset_to_sources: dict[str, list[str]] = field(
        init=False, default_factory=dict, repr=False
    )

    @classmethod
    def from_adapters(
        cls,
        *adapters: "SourceAdapter",
        calendars: Mapping[str, TradingCalendar] | None = None,
        store: Store | None = None,
        universe: Optional[Universe] = None,
        entity_meta: Optional[EntityMetadata] = None,
        default_sources: Optional[dict[str, str]] = None,
        named_adapters: Mapping[str, "SourceAdapter"] | None = None,
    ) -> "DataContext":
        """Build a DataContext from adapters without manual mapping boilerplate."""
        adapter_map: dict[str, "SourceAdapter"] = {}
        dataset_to_sources: dict[str, list[str]] = {}

        for adapter in adapters:
            if adapter.source_name in adapter_map:
                raise ValueError(
                    f"Duplicate adapter source_name: {adapter.source_name!r}"
                )
            adapter_map[adapter.source_name] = adapter
            for dataset in adapter.datasets:
                dataset_to_sources.setdefault(dataset, []).append(adapter.source_name)

        for name, adapter in (named_adapters or {}).items():
            if not name:
                raise ValueError("Adapter registration names must not be empty")
            if name in adapter_map:
                raise ValueError(f"Duplicate adapter registration: {name!r}")
            adapter_map[name] = adapter
            for dataset in adapter.datasets:
                dataset_to_sources.setdefault(dataset, []).append(name)

        derived_defaults = {
            dataset: sources[0]
            for dataset, sources in dataset_to_sources.items()
            if len(sources) == 1
        }
        merged_defaults = dict(derived_defaults)
        merged_defaults.update(default_sources or {})

        return cls(
            sources={},
            calendars=dict(calendars or {}),
            store=store,
            universe=universe,
            entity_meta=entity_meta,
            adapters=adapter_map,
            default_sources=merged_defaults or None,
        )

    def __post_init__(self) -> None:
        if isinstance(self.store, DuckDBParquetStore):
            self.pit = PITAccessor(self.store.conn())

        # Build reverse index: dataset → available sources
        if self.adapters:
            for source_name, adapter in self.adapters.items():
                for ds in adapter.datasets:
                    self._dataset_to_sources.setdefault(ds, []).append(source_name)

    def fetch_panel(self, source: str, q: Query) -> PanelFrame:
        """Legacy panel-building path for DataSource-backed loaders."""
        data_source = self.sources[source]
        try:
            schema = data_source.schemas().get(q.table)
        except Exception:
            schema = None

        release_col = schema.release_time_column if schema is not None else None
        fetch_query = q
        if q.columns and release_col is not None and release_col not in q.columns:
            fetch_query = replace(q, columns=[*q.columns, release_col])
        df = data_source.fetch(fetch_query)

        if schema is not None:
            panel = PanelFrame.from_long(
                df,
                time_col=schema.time_column,
                entity_col=schema.entity_column,
            )
        else:
            panel = PanelFrame.from_long(df)

        # Preserve availability supplied by the source, including unknown availability.
        if "asof_utc" not in panel.df.columns:
            panel.df["asof_utc"] = pd.NaT
        if release_col is not None and release_col != "asof_utc" and release_col in panel.df.columns:
            release = pd.to_datetime(panel.df[release_col], utc=True, format="mixed")
            available = pd.to_datetime(panel.df["asof_utc"], utc=True, format="mixed")
            panel.df["asof_utc"] = available.where(release.isna() | (available >= release), release)
            if fetch_query is not q and schema is not None and release_col not in schema.required_columns:
                panel.df.drop(columns=[release_col], inplace=True)

        # If the source provides a schema and it's a daily/business series,
        # map the input date labels to session close UTC timestamps using calendar.
        if (
            schema is not None and schema.native_freq in ("B", "D")
            and schema.event_time_column is None
        ):
            # determine calendar: prefer q.grid like 'sessions:XNYS' else default 'XNYS'
            cal_name = "XNYS"
            if q.grid and isinstance(q.grid, str) and ":" in q.grid:
                parts = q.grid.split(":", 1)
                if len(parts) == 2:
                    cal_name = parts[1]
            if cal_name in self.calendars:
                cal = self.calendars[cal_name]
                dates = pd.DatetimeIndex(panel.df.index.get_level_values("ts_utc"))
                entities = panel.df.index.get_level_values("entity_id")
                closes = [cal.session_close_utc(d) for d in dates]
                new_index = pd.MultiIndex.from_arrays(
                    [pd.DatetimeIndex(closes), entities], names=["ts_utc", "entity_id"]
                )
                panel = PanelFrame(panel.df.copy())
                panel.df.index = new_index

        # first apply start/end/entities pushdowns
        panel = panel.slice(start=q.start, end=q.end, entities=q.entities)
        if q.asof is not None:
            panel = panel.slice(end=q.asof)
            available = pd.to_datetime(panel.df["asof_utc"], utc=True, format="mixed")
            known_by_cutoff = available <= q.asof
            if release_col is None:
                known_by_cutoff |= available.isna()
            panel = PanelFrame(panel.df.loc[known_by_cutoff])
        if self.universe is not None:
            panel = self.universe.restrict_panel(panel)
        return panel.ensure_sorted()

    # ------------------------------------------------------------------
    # Unified data layer (v2 — SourceAdapter routing)
    # ------------------------------------------------------------------

    def _resolve_source(
        self, dataset: str, source: Optional[str] = None
    ) -> "SourceAdapter":
        """Resolve the adapter for a dataset, optionally overriding source."""
        if not self.adapters:
            raise KeyError(
                f"No adapters registered. Cannot resolve dataset '{dataset}'."
            )

        if source is not None:
            if source not in self.adapters:
                raise KeyError(
                    f"Source '{source}' not registered. "
                    f"Available: {sorted(self.adapters.keys())}"
                )
            adapter = self.adapters[source]
            if dataset not in adapter.datasets:
                raise KeyError(
                    f"Source '{source}' does not serve dataset '{dataset}'. "
                    f"It serves: {sorted(adapter.datasets)}"
                )
            return adapter

        # Use default_sources mapping
        if self.default_sources and dataset in self.default_sources:
            default_src = self.default_sources[dataset]
            if default_src not in self.adapters:
                raise KeyError(
                    f"Default source '{default_src}' for dataset '{dataset}' is not "
                    f"registered. Available: {sorted(self.adapters.keys())}"
                )
            adapter = self.adapters[default_src]
            if dataset not in adapter.datasets:
                raise KeyError(
                    f"Default source '{default_src}' does not serve dataset "
                    f"'{dataset}'. It serves: {sorted(adapter.datasets)}"
                )
            return adapter

        # Fallback: find any adapter that serves this dataset
        if dataset in self._dataset_to_sources:
            source_names = self._dataset_to_sources[dataset]
            if len(source_names) > 1:
                raise KeyError(
                    f"Multiple adapters serve dataset '{dataset}': "
                    f"{sorted(source_names)}. Configure default_sources or "
                    "pass source= explicitly."
                )
            src_name = source_names[0]
            return self.adapters[src_name]

        raise KeyError(
            f"No adapter found for dataset '{dataset}'. "
            f"Known datasets: {sorted(self._dataset_to_sources.keys())}"
        )

    def fetch(
        self,
        query: Query,
        *,
        source: Optional[str] = None,
        max_staleness: Optional[timedelta] = None,
        policy: FetchPolicy | None = None,
    ) -> "FetchResult":
        """Canonical fetch path: resolve an adapter and delegate."""
        adapter = self._resolve_source(query.table, source)
        resolve_fetch_policy(policy, max_staleness)
        contract = self._declared_contract(adapter, query.table)
        if contract is not None:
            contract.validate_query(query)
        if policy is None:
            result = adapter.fetch(query, max_staleness=max_staleness)
        else:
            _require_policy_keyword(adapter.fetch)
            result = cast(PolicyAwareSourceAdapter, adapter).fetch(
                query, max_staleness=max_staleness, policy=policy,
            )
        if contract is not None:
            contract.validate_result(query, result)
        if not result.complete and (policy is None or not policy.allow_partial):
            raise ValueError("Adapter returned a partial result without allow_partial")
        return replace(result, adapter_name=self._registration_name(adapter, query.table, source))

    def _registration_name(self, adapter: "SourceAdapter", dataset: str, source: str | None) -> str:
        if source is not None:
            return source
        if self.default_sources and dataset in self.default_sources:
            return self.default_sources[dataset]
        return next(name for name, item in (self.adapters or {}).items() if item is adapter)

    @staticmethod
    def _declared_contract(adapter: "SourceAdapter", dataset: str) -> DatasetContract | None:
        describe = getattr(adapter, "describe", None)
        if describe is None or getattr(describe, "__func__", None) is SourceAdapterBase.describe:
            # Compatibility: old third-party adapters have no declared guarantees.
            return None
        return describe(dataset)

    def describe(self, dataset: str, *, source: str | None = None) -> DatasetContract:
        """Inspect the resolved dataset without acquiring data."""
        adapter = self._resolve_source(dataset, source)
        contract = self._declared_contract(adapter, dataset)
        if contract is None:
            raise UnsupportedOperationError(f"{adapter.source_name} has no dataset descriptor")
        return contract

    def load(
        self,
        dataset: str,
        *,
        columns: Sequence[str],
        start: Optional[pd.Timestamp | str] = None,
        end: Optional[pd.Timestamp | str] = None,
        entities: Optional[Sequence[str]] = None,
        asof: Optional[pd.Timestamp | str] = None,
        vintage: VintageMode = "latest",
        vintage_id: Optional[str] = None,
        grid: Optional[str] = None,
        source: Optional[str] = None,
        max_staleness: Optional[timedelta] = None,
        policy: FetchPolicy | None = None,
    ) -> "FetchResult":
        """Happy-path source load without explicit Query construction."""
        return self.fetch(
            Query(
                table=dataset,
                columns=list(columns),
                start=start,
                end=end,
                entities=list(entities) if entities is not None else None,
                asof=asof,
                vintage=vintage,
                vintage_id=vintage_id,
                grid=grid,
            ),
            source=source,
            max_staleness=max_staleness,
            policy=policy,
        )

    def fetch_many(
        self,
        queries: list[Query],
        *,
        source: Optional[str] = None,
        max_staleness: Optional[timedelta] = None,
        policy: FetchPolicy | None = None,
    ) -> list["FetchResult"]:
        """Canonical batch fetch path, grouped by resolved adapter."""
        if not queries:
            return []
        resolve_fetch_policy(policy, max_staleness)

        grouped_queries: dict[int, tuple["SourceAdapter", list[tuple[int, Query]]]] = {}
        for idx, query in enumerate(queries):
            adapter = self._resolve_source(query.table, source)
            contract = self._declared_contract(adapter, query.table)
            if contract is not None:
                contract.validate_query(query)
            adapter_key = id(adapter)
            if adapter_key not in grouped_queries:
                grouped_queries[adapter_key] = (adapter, [])
            grouped_queries[adapter_key][1].append((idx, query))

        results: list[Optional["FetchResult"]] = [None] * len(queries)
        for adapter, indexed_queries in grouped_queries.values():
            batch_queries = [query for _, query in indexed_queries]
            if policy is None:
                batch_results = adapter.fetch_many(batch_queries, max_staleness=max_staleness)
            else:
                _require_policy_keyword(adapter.fetch_many)
                batch_results = cast(PolicyAwareSourceAdapter, adapter).fetch_many(
                    batch_queries, max_staleness=max_staleness, policy=policy,
                )
            if len(batch_results) != len(batch_queries):
                raise ValueError(
                    f"Adapter '{adapter.source_name}' returned {len(batch_results)} "
                    f"results for {len(batch_queries)} queries."
                )
            for (idx, query), result in zip(indexed_queries, batch_results):
                contract = self._declared_contract(adapter, query.table)
                if contract is not None:
                    contract.validate_result(query, result)
                if not result.complete and (policy is None or not policy.allow_partial):
                    raise ValueError("Adapter returned a partial result without allow_partial")
                results[idx] = replace(
                    result, adapter_name=self._registration_name(adapter, query.table, source),
                )

        if any(result is None for result in results):
            raise ValueError("fetch_many() did not populate every requested result.")
        return [result for result in results if result is not None]

    def prefetch(
        self,
        dataset: str,
        *,
        source: Optional[str] = None,
        asof_range: tuple[date, date] | None = None,
    ) -> "CacheManifest":
        """Warm cache for a dataset via the resolved adapter."""
        adapter = self._resolve_source(dataset, source)
        contract = self._declared_contract(adapter, dataset)
        if contract is not None and not contract.supports_prefetch:
            raise UnsupportedOperationError(f"{adapter.source_name} does not support prefetch")
        return adapter.prefetch(dataset, asof_range=asof_range)
