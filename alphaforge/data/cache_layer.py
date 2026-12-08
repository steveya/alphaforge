"""Unified cache layer for PIT and non-PIT data.

Stores data in DuckDB tables with source isolation and staleness tracking.
PIT data goes to ``cache_pit_observations``, non-PIT to
``cache_market_observations``, and freshness metadata to ``cache_manifest``.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from typing import Optional

import duckdb
import pandas as pd

from .acquisition import (
    AcquisitionManifest,
    _build_acquisition_manifest,
    _PayloadEvidence,
    _ReceiptFormat,
    _ReceiptOrigin,
    configured_source_id,
)
from .contracts import AvailabilityPrecision, DatasetContract, FetchPolicy, resolve_fetch_policy
from .query import Query
from .types import CacheManifest, StaleDataWarning

_PIT_TABLE = "cache_pit_observations"
_MARKET_TABLE = "cache_market_observations"
_MANIFEST_TABLE = "cache_manifest"
_FETCH_TABLE = "cache_fetches"


def filter_observations(
    df: pd.DataFrame, query: Query, *, availability_precision: AvailabilityPrecision = "timestamp"
) -> pd.DataFrame:
    """Apply canonical observation bounds and availability without changing dtypes."""
    out = df.copy()
    if "obs_date" in out:
        obs_dates = pd.to_datetime(out["obs_date"], utc=True, format="mixed")
        mask = pd.Series(True, index=out.index)
        if query.start is not None:
            mask &= obs_dates >= query.start
        if query.end is not None:
            mask &= obs_dates <= query.end
        out = out.loc[mask]
    if query.entities is not None and "series_key" in out:
        out = out[out["series_key"].isin(query.entities)]
    if query.asof is not None and "asof_utc" in out:
        available = pd.to_datetime(out["asof_utc"], utc=True, format="mixed")
        cutoff = query.asof
        if availability_precision == "date":
            available = available.dt.normalize()
            cutoff = cutoff.normalize()
        out = out[available <= cutoff]
    sort_cols = [c for c in ("series_key", "obs_date", "asof_utc") if c in out]
    if sort_cols:
        out = out.drop_duplicates(sort_cols, keep="last").sort_values(sort_cols, kind="stable")
    return out.reset_index(drop=True)


def _utc_naive(ts: pd.Timestamp | None) -> pd.Timestamp | None:
    return pd.to_datetime(ts, utc=True).tz_localize(None) if ts is not None else None


class CacheLayer:
    """Unified cache backed by a DuckDB connection.

    Parameters
    ----------
    conn : duckdb.DuckDBPyConnection
        An open DuckDB connection (in-memory or file-backed).
    namespace : str
        Stable identity for the configured source. Legacy rows belong to
        ``"default"``; namespaces isolate observations, acquisitions, and manifests.
    """

    def __init__(self, conn: duckdb.DuckDBPyConnection, *, namespace: str = "default") -> None:
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("Cache namespace must be a nonempty string.")
        self._conn = conn
        self._namespace = namespace
        self._ensure_tables()

    @property
    def namespace(self) -> str:
        """Stable configured-source identity used by this cache instance."""
        return self._namespace

    # ------------------------------------------------------------------
    # Table setup
    # ------------------------------------------------------------------

    def _ensure_tables(self) -> None:
        self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {_PIT_TABLE} (
                series_key  TEXT NOT NULL,
                obs_date    TIMESTAMP NOT NULL,
                asof_utc    TIMESTAMP NOT NULL,
                value       DOUBLE,
                source      TEXT NOT NULL,
                dataset     TEXT NOT NULL,
                namespace   TEXT NOT NULL DEFAULT 'default'
            )
        """)
        self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {_MARKET_TABLE} (
                series_key  TEXT NOT NULL,
                obs_date    TIMESTAMP NOT NULL,
                value       DOUBLE,
                source      TEXT NOT NULL,
                dataset     TEXT NOT NULL,
                namespace   TEXT NOT NULL DEFAULT 'default'
            )
        """)
        self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {_MANIFEST_TABLE} (
                dataset      TEXT NOT NULL,
                source       TEXT NOT NULL,
                populated_at TIMESTAMP NOT NULL,
                row_count    INTEGER NOT NULL,
                entity_keys  TEXT,
                min_obs_date TIMESTAMP,
                max_obs_date TIMESTAMP,
                namespace TEXT NOT NULL DEFAULT 'default',
                UNIQUE(dataset, source, namespace)
            )
        """)
        # Acquisitions retain complete frames and their actual request coverage.
        # Legacy observation rows deliberately do not imply complete coverage.
        self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {_FETCH_TABLE} (
                dataset TEXT NOT NULL,
                source TEXT NOT NULL,
                series_key TEXT,
                is_pit BOOLEAN NOT NULL,
                variant TEXT NOT NULL,
                range_start TIMESTAMP,
                range_end TIMESTAMP,
                populated_at TIMESTAMP NOT NULL,
                payload BLOB NOT NULL,
                namespace TEXT NOT NULL DEFAULT 'default'
            )
        """)
        self._migrate_namespace_schema()
        self._conn.execute(f"ALTER TABLE {_MANIFEST_TABLE} ADD COLUMN IF NOT EXISTS entity_keys_json TEXT")
        self._conn.execute(f"ALTER TABLE {_FETCH_TABLE} ADD COLUMN IF NOT EXISTS acquisition_id TEXT")
        self._conn.execute(f"ALTER TABLE {_FETCH_TABLE} ADD COLUMN IF NOT EXISTS acquisition_manifest TEXT")

    def _migrate_namespace_schema(self) -> None:
        """Keep pre-namespace rows accessible only through the default namespace."""
        tables = (_PIT_TABLE, _MARKET_TABLE, _FETCH_TABLE, _MANIFEST_TABLE)
        legacy_tables = [
            table
            for table in tables
            if "namespace" not in {
                row[1] for row in self._conn.execute(f"PRAGMA table_info('{table}')").fetchall()
            }
        ]
        if not legacy_tables:
            return
        self._conn.execute("BEGIN TRANSACTION")
        try:
            for table in legacy_tables:
                if table != _MANIFEST_TABLE:
                    self._conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN namespace TEXT DEFAULT 'default'"
                    )
            if _MANIFEST_TABLE in legacy_tables:
                # DuckDB cannot alter a UNIQUE constraint in place.
                migrated = "_cache_manifest_namespace_migration"
                self._conn.execute(f"""
                    CREATE TABLE {migrated} (
                        dataset TEXT NOT NULL,
                        source TEXT NOT NULL,
                        populated_at TIMESTAMP NOT NULL,
                        row_count INTEGER NOT NULL,
                        entity_keys TEXT,
                        min_obs_date TIMESTAMP,
                        max_obs_date TIMESTAMP,
                        namespace TEXT NOT NULL DEFAULT 'default',
                        UNIQUE(dataset, source, namespace)
                    )
                """)
                columns = "dataset, source, populated_at, row_count, entity_keys, min_obs_date, max_obs_date"
                self._conn.execute(
                    f"INSERT INTO {migrated} ({columns}) SELECT {columns} FROM {_MANIFEST_TABLE}"
                )
                self._conn.execute(f"DROP TABLE {_MANIFEST_TABLE}")
                self._conn.execute(f"ALTER TABLE {migrated} RENAME TO {_MANIFEST_TABLE}")
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    # ------------------------------------------------------------------
    # Store
    # ------------------------------------------------------------------

    @contextmanager
    def _write_transaction(self, *, has_rows: bool) -> Iterator[None]:
        self._conn.execute("BEGIN TRANSACTION")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        finally:
            # DuckDB cannot unregister a relation while the transaction is aborted.
            if has_rows:
                self._conn.unregister("_cache_insert")

    def store(
        self,
        df: pd.DataFrame,
        *,
        dataset: str,
        source: str,
        is_pit: bool,
    ) -> None:
        """Upsert observation identities and update the aggregate manifest."""
        with self._write_transaction(has_rows=not df.empty):
            self._store_observations(df, dataset=dataset, source=source, is_pit=is_pit)
            if not df.empty:
                # A legacy write does not describe query coverage or variants.
                # Discard affected snapshots rather than serve an older payload.
                self._conn.execute(
                    f"DELETE FROM {_FETCH_TABLE} WHERE dataset = ? AND source = ? AND namespace = ?",
                    [dataset, source, self._namespace],
                )

    def _store_observations(
        self, df: pd.DataFrame, *, dataset: str, source: str, is_pit: bool
    ) -> None:
        if df.empty:
            return

        table = _PIT_TABLE if is_pit else _MARKET_TABLE
        now = datetime.now(timezone.utc)

        # Build insert frame with required columns
        insert_df = df.copy()
        insert_df["source"] = source
        insert_df["dataset"] = dataset
        insert_df["namespace"] = self._namespace
        if not is_pit and "value" not in insert_df and "close" in insert_df:
            insert_df["value"] = insert_df["close"]

        if is_pit:
            cols = ["series_key", "obs_date", "asof_utc", "value", "source", "dataset", "namespace"]
        else:
            cols = ["series_key", "obs_date", "value", "source", "dataset", "namespace"]

        insert_df = insert_df[cols]
        for col in ("obs_date", "asof_utc"):
            if col in insert_df:
                dates = pd.to_datetime(insert_df[col], utc=True, format="mixed")
                if dates.dt.nanosecond.fillna(0).ne(0).any():
                    raise ValueError(f"Cached {col} must be representable in microseconds")
                insert_df[col] = dates.dt.tz_localize(None).astype("datetime64[us]")
        keys = ["source", "dataset", "namespace", "series_key", "obs_date"]
        if is_pit:
            keys.append("asof_utc")
        insert_df = insert_df.drop_duplicates(keys, keep="last")
        self._conn.register("_cache_insert", insert_df)
        col_list = ", ".join(cols)
        identity = " AND ".join(f"{table}.{key} = _cache_insert.{key}" for key in keys)
        self._conn.execute(f"DELETE FROM {table} USING _cache_insert WHERE {identity}")
        self._conn.execute(f"INSERT INTO {table} ({col_list}) SELECT {col_list} FROM _cache_insert")

        # Update manifest — query aggregate stats from the full table
        # Get total row count for this dataset+source in the table
        total_rows_row = self._conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE dataset = ? AND source = ? AND namespace = ?",
            [dataset, source, self._namespace],
        ).fetchone()
        total_rows = int(total_rows_row[0]) if total_rows_row is not None else 0

        # Get all entity keys for this dataset+source
        all_keys = self._conn.execute(
            f"SELECT DISTINCT series_key FROM {table} WHERE dataset = ? AND source = ? AND namespace = ? ORDER BY series_key",
            [dataset, source, self._namespace],
        ).fetchdf()["series_key"].tolist()

        all_min_row = self._conn.execute(
            f"SELECT MIN(obs_date) FROM {table} WHERE dataset = ? AND source = ? AND namespace = ?",
            [dataset, source, self._namespace],
        ).fetchone()
        all_min = all_min_row[0] if all_min_row is not None else None
        all_max_row = self._conn.execute(
            f"SELECT MAX(obs_date) FROM {table} WHERE dataset = ? AND source = ? AND namespace = ?",
            [dataset, source, self._namespace],
        ).fetchone()
        all_max = all_max_row[0] if all_max_row is not None else None

        entity_keys_str = ",".join(all_keys)

        self._conn.execute(
            f"""INSERT INTO {_MANIFEST_TABLE}
            (dataset, source, populated_at, row_count, entity_keys, min_obs_date, max_obs_date, namespace,
             entity_keys_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (dataset, source, namespace) DO UPDATE SET
                populated_at = excluded.populated_at,
                row_count = excluded.row_count,
                entity_keys = excluded.entity_keys,
                min_obs_date = excluded.min_obs_date,
                max_obs_date = excluded.max_obs_date,
                entity_keys_json = excluded.entity_keys_json""",
            [dataset, source, now, total_rows, entity_keys_str, all_min, all_max, self._namespace,
             json.dumps(all_keys)],
        )

    def store_fetch(
        self,
        df: pd.DataFrame,
        *,
        query: Query,
        source: str,
        is_pit: bool,
        series_key: str | None = None,
        variant: str = "",
    ) -> None:
        """Cache a successful complete acquisition, including an empty result.

        ``series_key=None`` denotes a bulk acquisition containing all entities.
        The caller supplies coverage in canonical observation time; ``variant``
        isolates source options or selected snapshots (for example FRED asof).
        Frames are serialized as Parquet to retain all columns and dtypes.
        """
        frame, payload = _encode_fetch(df)
        self._store_fetch(frame, payload, query=query, source=source, is_pit=is_pit,
                          series_key=series_key, variant=variant, manifest=None)

    def _store_fetch(
        self,
        frame: pd.DataFrame,
        payload: bytes,
        *,
        query: Query,
        source: str,
        is_pit: bool,
        series_key: str | None,
        variant: str,
        manifest: AcquisitionManifest | None,
    ) -> None:
        start, end = _utc_naive(query.start), _utc_naive(query.end)
        # DuckDB's TIMESTAMP stores microseconds. Record only known coverage,
        # and invalidate outward so a refresh cannot leave an overlapping payload.
        coverage_start = start.ceil("us") if start is not None else None
        coverage_end = end.floor("us") if end is not None else None
        overlap_start = start.floor("us") if start is not None else None
        overlap_end = end.ceil("us") if end is not None else None
        with self._write_transaction(has_rows=not frame.empty):
            self._store_observations(frame, dataset=query.table, source=source, is_pit=is_pit)
            # Any overlapping older acquisition may contain superseded values.
            # Unknown bounds are conservatively treated as overlapping here.
            self._conn.execute(
                f"""DELETE FROM {_FETCH_TABLE}
                    WHERE dataset = ? AND source = ? AND namespace = ? AND is_pit = ? AND variant = ?
                    AND (series_key IS NULL OR ? IS NULL OR series_key = ?)
                    AND (range_start IS NULL OR ? IS NULL OR range_start <= ?)
                    AND (range_end IS NULL OR ? IS NULL OR range_end >= ?)""",
                [query.table, source, self._namespace, is_pit, variant, series_key, series_key,
                 overlap_end, overlap_end, overlap_start, overlap_start],
            )
            self._conn.execute(
                f"""INSERT INTO {_FETCH_TABLE}
                    (dataset, source, series_key, is_pit, variant, range_start, range_end, populated_at,
                     payload, namespace, acquisition_id, acquisition_manifest)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [query.table, source, series_key, is_pit, variant, coverage_start, coverage_end,
                 datetime.now(timezone.utc), payload, self._namespace,
                 manifest.acquisition_id if manifest is not None else None,
                 manifest.to_json() if manifest is not None else None],
            )

    def lookup_fetch(
        self,
        *,
        query: Query,
        source: str,
        is_pit: bool,
        series_key: str | None = None,
        variant: str = "",
        max_staleness: timedelta | None = None,
        policy: FetchPolicy | None = None,
    ) -> tuple[pd.DataFrame, datetime] | None:
        """Read the cached frame and insertion time."""
        hit = self.lookup_fetch_with_manifest(
            query=query, source=source, is_pit=is_pit, series_key=series_key,
            variant=variant, max_staleness=max_staleness, policy=policy,
        )
        return (hit[0], hit[1]) if hit is not None else None

    def lookup_fetch_with_manifest(
        self,
        *,
        query: Query,
        source: str,
        is_pit: bool,
        series_key: str | None = None,
        variant: str = "",
        max_staleness: timedelta | None = None,
        policy: FetchPolicy | None = None,
    ) -> tuple[pd.DataFrame, datetime, AcquisitionManifest | None] | None:
        """Read one acquisition covering the whole request, or miss.

        A missing bound matches only another missing bound: provider defaults
        do not necessarily mean all history. Disjoint acquisitions are never
        stitched or assumed to cover the gap between their observed rows.

        Explicit ``reuse`` policies miss when expired; ``allow_stale`` warns
        and returns the payload. Legacy ``max_staleness`` retains warn-only
        behavior, except zero always forces a miss.
        """
        effective_policy = resolve_fetch_policy(policy, max_staleness)
        if effective_policy.cache_mode == "refresh":
            return None
        start, end = _utc_naive(query.start), _utc_naive(query.end)
        start = start.floor("us") if start is not None else None
        end = end.ceil("us") if end is not None else None
        row = self._conn.execute(
            f"""SELECT payload, populated_at, acquisition_id, acquisition_manifest FROM {_FETCH_TABLE}
                WHERE dataset = ? AND source = ? AND namespace = ? AND is_pit = ? AND variant = ?
                AND series_key IS NOT DISTINCT FROM ?
                AND ((range_start IS NULL AND ? IS NULL) OR range_start <= ?)
                AND ((range_end IS NULL AND ? IS NULL) OR range_end >= ?)
                ORDER BY populated_at DESC LIMIT 1""",
            [query.table, source, self._namespace, is_pit, variant, series_key, start, start, end, end],
        ).fetchone()
        if row is None:
            return None
        cached_at = pd.to_datetime(row[1], utc=True).to_pydatetime()
        if effective_policy.max_age is not None:
            age = datetime.now(timezone.utc) - cached_at
            if age > effective_policy.max_age:
                if effective_policy.cache_mode == "reuse":
                    return None
                warnings.warn(
                    f"Stale cache for {query.table}/{source}: age={age}, threshold={effective_policy.max_age}",
                    StaleDataWarning,
                    stacklevel=2,
                )
        manifest = None
        if row[2] is not None or row[3] is not None:
            manifest = _verified_receipt(row[0], row[2], row[3], source=source, dataset=query.table)
            if manifest is None:
                return None
        return pd.read_parquet(BytesIO(row[0])), cached_at, manifest

    def get_acquisition_manifest(self, acquisition_id: str) -> AcquisitionManifest | None:
        """Read a receipt for a retained acquisition in this namespace."""
        row = self._conn.execute(
            f"""SELECT payload, acquisition_manifest, source, dataset FROM {_FETCH_TABLE}
                WHERE namespace = ? AND acquisition_id = ?""",
            [self._namespace, acquisition_id],
        ).fetchone()
        if row is None:
            return None
        return _verified_receipt(row[0], acquisition_id, row[1], source=row[2], dataset=row[3])

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def lookup(
        self,
        *,
        series_key: str,
        dataset: str,
        source: str,
        is_pit: bool,
        max_staleness: Optional[timedelta] = None,
    ) -> Optional[tuple[pd.DataFrame, datetime]]:
        """Look up cached data for a series.

        Returns
        -------
        (DataFrame, cached_at) if found, else None.

        If *max_staleness* is ``timedelta(0)``, always returns None (force miss).
        If cache is older than *max_staleness*, emits :class:`StaleDataWarning`
        but still returns data.
        """
        # Check manifest for this dataset+source
        manifest_row = self._conn.execute(
            f"SELECT populated_at FROM {_MANIFEST_TABLE} WHERE dataset = ? AND source = ? AND namespace = ?",
            [dataset, source, self._namespace],
        ).fetchone()

        if manifest_row is None:
            return None

        cached_at = manifest_row[0]
        if isinstance(cached_at, str):
            cached_at = pd.Timestamp(cached_at).to_pydatetime()
        if not isinstance(cached_at, datetime):
            cached_at = pd.Timestamp(cached_at).to_pydatetime()
        if cached_at.tzinfo is None:
            cached_at = cached_at.replace(tzinfo=timezone.utc)

        # Staleness check
        if max_staleness is not None:
            age = datetime.now(timezone.utc) - cached_at
            if max_staleness == timedelta(0):
                return None
            if age > max_staleness:
                warnings.warn(
                    f"Stale cache for {dataset}/{source}: "
                    f"age={age}, threshold={max_staleness}",
                    StaleDataWarning,
                    stacklevel=2,
                )

        # Query the data
        table = _PIT_TABLE if is_pit else _MARKET_TABLE
        df = self._conn.execute(
            f"SELECT * FROM {table} WHERE series_key = ? AND dataset = ? AND source = ? AND namespace = ? "
            f"ORDER BY obs_date{', asof_utc' if is_pit else ''}",
            [series_key, dataset, source, self._namespace],
        ).fetchdf()

        if df.empty:
            return None

        # Drop internal columns before returning
        drop_cols = [c for c in ("source", "dataset", "namespace") if c in df.columns]
        df = df.drop(columns=drop_cols)

        return df, cached_at

    # ------------------------------------------------------------------
    # Manifest
    # ------------------------------------------------------------------

    def get_manifest(
        self, *, dataset: str, source: str
    ) -> Optional[CacheManifest]:
        """Return the manifest for a dataset+source, or None."""
        row = self._conn.execute(
            f"SELECT populated_at, row_count, entity_keys, min_obs_date, max_obs_date, entity_keys_json "
            f"FROM {_MANIFEST_TABLE} WHERE dataset = ? AND source = ? AND namespace = ?",
            [dataset, source, self._namespace],
        ).fetchone()

        if row is None:
            return None

        populated_at = row[0]
        if isinstance(populated_at, str):
            populated_at = pd.Timestamp(populated_at).to_pydatetime()
        if not isinstance(populated_at, datetime):
            populated_at = pd.Timestamp(populated_at).to_pydatetime()
        if populated_at.tzinfo is None:
            populated_at = populated_at.replace(tzinfo=timezone.utc)

        entity_keys = json.loads(row[5]) if row[5] is not None else [
            key for key in (row[2] or "").split(",") if key
        ]

        min_obs = row[3]
        max_obs = row[4]
        # Convert to date
        if min_obs is not None:
            if hasattr(min_obs, "date"):
                min_obs = min_obs.date() if callable(min_obs.date) else min_obs
            else:
                min_obs = pd.Timestamp(min_obs).date()
        else:
            min_obs = date.min
        if max_obs is not None:
            if hasattr(max_obs, "date"):
                max_obs = max_obs.date() if callable(max_obs.date) else max_obs
            else:
                max_obs = pd.Timestamp(max_obs).date()
        else:
            max_obs = date.min

        return CacheManifest(
            dataset=dataset,
            source=source,
            entity_keys=entity_keys,
            asof_range=(min_obs, max_obs),
            populated_at=populated_at,
            row_count=row[1],
        )

    # ------------------------------------------------------------------
    # Test helpers
    # ------------------------------------------------------------------

    def _force_manifest_age(
        self, *, dataset: str, source: str, age: timedelta
    ) -> None:
        """Test helper: backdate the manifest's populated_at."""
        old_time = datetime.now(timezone.utc) - age
        self._conn.execute(
            f"UPDATE {_MANIFEST_TABLE} SET populated_at = ? "
            f"WHERE dataset = ? AND source = ? AND namespace = ?",
            [old_time, dataset, source, self._namespace],
        )
        self._conn.execute(
            f"UPDATE {_FETCH_TABLE} SET populated_at = ? WHERE dataset = ? AND source = ? AND namespace = ?",
            [old_time, dataset, source, self._namespace],
        )



def _encode_fetch(df: pd.DataFrame) -> tuple[pd.DataFrame, bytes]:
    keys = [col for col in ("series_key", "obs_date", "asof_utc") if col in df]
    frame = df.drop_duplicates(keys, keep="last") if keys else df
    return frame, frame.to_parquet(index=False)


def _verified_receipt(
    payload: bytes, acquisition_id: str | None, serialized: str | None, *, source: str, dataset: str,
) -> AcquisitionManifest | None:
    if acquisition_id is None or serialized is None:
        return None
    try:
        manifest = AcquisitionManifest.from_json(serialized)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if (
        manifest.acquisition_id != acquisition_id or manifest.source != source
        or manifest.dataset != dataset or manifest.payload_sha256 != sha256(payload).hexdigest()
    ):
        return None
    return manifest


def record_adapter_acquisition(
    frame: pd.DataFrame,
    *,
    query: Query,
    source: str,
    namespace: str,
    contract: DatasetContract,
    parser_version: str,
    acquired_at: pd.Timestamp,
    cache: CacheLayer | None,
    series_key: str | None = None,
    variant: str = "",
    units: tuple[tuple[str, str], ...] = (),
) -> AcquisitionManifest:
    """Capture decoded adapter output and optionally retain its exact bytes."""
    frame, payload = _encode_fetch(frame)
    request = query if series_key is None else Query(
        query.table, [], start=query.start, end=query.end, asof=query.asof, entities=[series_key],
    )
    receipt = _build_acquisition_manifest(
        frame,
        query=request,
        origin=_ReceiptOrigin(
            source=source,
            configuration=configured_source_id(source, cache.namespace if cache is not None else namespace),
            parser_version=parser_version,
        ),
        payload=_PayloadEvidence(
            kind="normalized_parquet",
            sha256=sha256(payload).hexdigest(),
            retention="replaceable_cache" if cache is not None else "none",
            acquired_at=acquired_at,
        ),
        receipt_format=_ReceiptFormat(result=contract, units=units),
    )
    if cache is not None:
        cache._store_fetch(
            frame, payload, query=query, source=source,
            is_pit=contract.result_kind in ("snapshot", "revisions"),
            series_key=series_key, variant=variant, manifest=receipt,
        )
    return receipt
