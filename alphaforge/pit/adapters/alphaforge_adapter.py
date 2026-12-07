"""Adapter for fetching data from AlphaForge PIT storage."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime
from typing import Any

import pandas as pd

from alphaforge.data.context import DataContext
from alphaforge.data.query import Query
from alphaforge.pit.accessor import PITAccessor
from alphaforge.pit.adapters.alphaforge_layer import AlphaForgePITLayer
from alphaforge.pit.adapters.base import PITAdapter
from alphaforge.pit.observation import PITObservation, SeriesMetadata
from alphaforge.pit.utils.timestamps import coerce_utc_timestamp, normalize_utc_day
from alphaforge.time.ref_period import RefFreq, RefPeriod


def _normalize_obs_date_key(value: object) -> date:
    """Read the UTC observation day from a stored observation timestamp."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value

    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError("obs_date is missing or NaT")
    return normalize_utc_day(ts)


def _inclusive_day_bound(value: date) -> pd.Timestamp:
    stamp = coerce_utc_timestamp(value)
    if isinstance(value, datetime):
        return stamp
    # DuckDB stores these timestamps at microsecond precision.
    return stamp + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)


class AlphaForgePITAdapter(PITAdapter):
    """Point-in-time data adapter for AlphaForge."""

    def __init__(self, ctx: DataContext) -> None:
        if ctx.pit is None:
            raise ValueError("AlphaForge PIT adapter requires PIT-enabled DataContext")
        self._ctx = ctx
        self._pit: PITAccessor = ctx.pit
        self._layer = AlphaForgePITLayer(ctx)

    @property
    def name(self) -> str:
        return "alphaforge"

    def supports_pit(self, series_id: str) -> bool:
        return True

    def list_vintages(self, query_series_key: str) -> list[date]:
        conn = self._pit.conn
        rows = conn.execute(
            "SELECT DISTINCT asof_utc FROM pit_observations WHERE series_key = ?",
            [query_series_key],
        ).fetchall()
        if not rows:
            return []
        return sorted(
            {pd.Timestamp(row[0], tz="UTC").date() for row in rows if row[0] is not None}
        )

    def list_pit_observations_asof(
        self,
        *,
        series_key: str,
        obs_date: date,
        asof_date: date,
    ) -> pd.DataFrame:
        return self._layer.list_pit_observations_asof(
            series_key=series_key,
            obs_date=obs_date,
            asof_date=asof_date,
        )

    def list_pit_observations_asof_multi(self, requests: pd.DataFrame) -> pd.DataFrame:
        return self._layer.list_pit_observations_asof_multi(requests)

    def fetch_asof(
        self,
        series_id: str,
        asof_date: date,
        start: date | None = None,
        end: date | None = None,
        *,
        metadata: SeriesMetadata | None = None,
        ingest_from_ctx_source: bool = True,
        **kwargs: Any,
    ) -> list[PITObservation]:
        source_series_id = metadata.source_series_id if metadata else series_id
        query_series_key = metadata.series_key if metadata else series_id

        asof_ts = _inclusive_day_bound(asof_date)
        start_ts = coerce_utc_timestamp(start) if start is not None else None
        end_ts = _inclusive_day_bound(end) if end is not None else None

        if ingest_from_ctx_source and "fred" in self._ctx.sources:
            query = Query(
                table="fred_series",
                columns=["value"],
                entities=[source_series_id],
                start=start_ts,
                end=end_ts,
                asof=asof_ts,
            )
            panel = self._ctx.fetch_panel("fred", query)
            panel_df = panel.df.reset_index()
            required = {"entity_id", "ts_utc", "asof_utc", "value"}
            missing = required - set(panel_df.columns)
            if missing:
                raise ValueError(
                    f"Unexpected alphaforge panel schema; missing {sorted(missing)}"
                )

            if metadata is None:
                series_key_values = panel_df["entity_id"]
            else:
                series_key_values = [query_series_key] * len(panel_df)
            pit_df = pd.DataFrame(
                {
                    "series_key": series_key_values,
                    "obs_date": pd.to_datetime(panel_df["ts_utc"], utc=True).dt.floor("D"),
                    "asof_utc": pd.to_datetime(panel_df["asof_utc"], utc=True),
                    "value": panel_df["value"],
                    "source": pd.NA,
                    "revision_id": pd.NA,
                    "meta_json": pd.NA,
                    "release_time_utc": pd.NaT,
                }
            )
            self._pit.upsert_pit_observations(pit_df)

        snap = self._layer.snapshot(query_series_key, asof=asof_ts, start=start_ts, end=end_ts)

        observations = []
        series_key = metadata.series_key if metadata else series_id
        source_series_id = metadata.source_series_id if metadata else series_id
        frequency = metadata.frequency if metadata else ""
        source = metadata.source if metadata else "alphaforge"
        for obs_date_val, value in snap.items():
            obs = PITObservation(
                series_key=series_key,
                source=source,
                source_series_id=source_series_id,
                asof_date=asof_date,
                vintage_date=asof_date,
                obs_date=_normalize_obs_date_key(obs_date_val),
                value=float(value),
                frequency=frequency,
            )
            observations.append(obs)
        return observations

    def fetch_asof_many(
        self,
        *,
        series_keys: Iterable[str],
        asof_date: date,
        start: date | None = None,
        end: date | None = None,
        metadata_by_key: dict[str, SeriesMetadata] | None = None,
        ingest_from_ctx_source: bool = True,
    ) -> dict[str, list[PITObservation]]:
        """Fetch multiple series snapshots at once using a single PIT query."""
        keys = [str(key) for key in series_keys]
        if not keys:
            return {}

        if ingest_from_ctx_source and "fred" in self._ctx.sources:
            return {
                key: self.fetch_asof(
                    key,
                    asof_date,
                    start=start,
                    end=end,
                    metadata=(metadata_by_key or {}).get(key),
                    ingest_from_ctx_source=ingest_from_ctx_source,
                )
                for key in keys
            }

        asof_ts = _inclusive_day_bound(asof_date)
        start_ts = coerce_utc_timestamp(start) if start is not None else None
        end_ts = _inclusive_day_bound(end) if end is not None else None
        metadata_map = metadata_by_key or {}
        request_keys_by_series: dict[str, list[str]] = {}
        for key in dict.fromkeys(keys):
            metadata = metadata_map.get(key)
            query_key = metadata.series_key if metadata else key
            request_keys_by_series.setdefault(query_key, []).append(key)
        batch = self._layer.snapshot_multi(
            request_keys_by_series, asof=asof_ts, start=start_ts, end=end_ts
        )
        grouped: dict[str, list[PITObservation]] = {key: [] for key in keys}

        if batch.empty:
            return grouped

        for row in batch.itertuples(index=False):
            query_series_key = str(row.series_key)
            obs_date_val = _normalize_obs_date_key(row.obs_date)
            for request_key in request_keys_by_series[query_series_key]:
                meta = metadata_map.get(request_key)
                obs = PITObservation(
                    series_key=query_series_key,
                    source=meta.source if meta else "alphaforge",
                    source_series_id=meta.source_series_id if meta else request_key,
                    asof_date=asof_date,
                    vintage_date=asof_date,
                    obs_date=obs_date_val,
                    value=float(row.value),
                    frequency=meta.frequency if meta else "",
                )
                grouped[request_key].append(obs)

        return grouped

    def fetch_asof_ref(
        self,
        series_id: str,
        asof_date: date,
        start_ref: str | RefPeriod | None = None,
        end_ref: str | RefPeriod | None = None,
        *,
        freq: RefFreq | None = None,
        metadata: SeriesMetadata | None = None,
    ) -> list[PITObservation]:
        query_series_key = metadata.series_key if metadata else series_id
        asof_ts = _inclusive_day_bound(asof_date)
        snap = self._layer.snapshot_ref(
            query_series_key,
            asof=asof_ts,
            start_ref=start_ref,
            end_ref=end_ref,
            freq=freq,
            obs_date_anchor=(metadata.obs_date_anchor or "end") if metadata else "end",
        )
        observations = []
        series_key = metadata.series_key if metadata else series_id
        source_series_id = metadata.source_series_id if metadata else series_id
        source = metadata.source if metadata else "alphaforge"
        frequency = metadata.frequency if metadata else (freq.value if freq else "")
        for obs_date_val, value in snap.items():
            obs = PITObservation(
                series_key=series_key,
                source=source,
                source_series_id=source_series_id,
                asof_date=asof_date,
                vintage_date=asof_date,
                obs_date=_normalize_obs_date_key(obs_date_val),
                value=float(value),
                frequency=frequency,
            )
            observations.append(obs)
        return observations

    def fetch_revisions_ref(
        self,
        series_id: str,
        ref: str | RefPeriod,
        start_asof: date | None = None,
        end_asof: date | None = None,
        *,
        freq: RefFreq | None = None,
        metadata: SeriesMetadata | None = None,
    ) -> pd.Series:
        start_ts = coerce_utc_timestamp(start_asof) if start_asof is not None else None
        end_ts = _inclusive_day_bound(end_asof) if end_asof is not None else None
        query_series_key = metadata.series_key if metadata else series_id
        series = self._layer.revisions_ref(
            query_series_key,
            ref,
            start_asof=start_ts,
            end_asof=end_ts,
            freq=freq,
            obs_date_anchor=(metadata.obs_date_anchor or "end") if metadata else "end",
        )
        if metadata is not None:
            series = series.rename(metadata.series_key)
        return series
