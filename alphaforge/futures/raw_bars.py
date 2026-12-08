"""Access local First Rate 5-minute bar directories for non-futures assets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, time, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd
from pytz.exceptions import AmbiguousTimeError

from ..data.adapter import SourceAdapterBase
from ..data.context import DataContext
from ..data.contracts import (
    DatasetContract,
    FetchPolicy,
    UnsupportedOperationError,
    resolve_fetch_policy,
)
from ..data.query import Query
from ..data.types import AcquisitionMetadata, FetchResult
from ..store.store import Store
from ..time.calendar import TradingCalendar
from ._text import read_bar_text

_FULL_FILE_SUFFIX = "_full_5min.txt"


@dataclass(frozen=True)
class _BarDatasetSpec:
    config_attr: str
    default_dir_name: str
    layout: str
    entity_col: str = "symbol"
    time_col: str = "available_at_utc"


RAW_BAR_DATASET_SPECS: dict[str, _BarDatasetSpec] = {
    "fx.contract_price_5m": _BarDatasetSpec(
        config_attr="fx_source_dir",
        default_dir_name="fx_contract_price_5m",
        layout="fx_ohlcv",
    ),
    "crypto.contract_price_5m": _BarDatasetSpec(
        config_attr="crypto_source_dir",
        default_dir_name="crypto_contract_price_5m",
        layout="ohlcv",
    ),
    "index.level_5m": _BarDatasetSpec(
        config_attr="index_source_dir",
        default_dir_name="index_level_5m",
        layout="ohlc",
    ),
}


def _maybe_dir(path: Path) -> Path | None:
    return path if path.exists() and path.is_dir() else None


def _fx_raw_starts(raw: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(
        raw["trade_date"].str.strip() + " " + raw["trade_time"].str.strip(),
        format="%Y%m%d %H:%M:%S",
        errors="coerce",
    )


def _file_identity(path: Path) -> tuple[int, int, int]:
    status = path.stat()
    return (status.st_ino, status.st_size, status.st_mtime_ns)


@dataclass(frozen=True)
class FirstRateCloseMarks:
    """Close observations and the identity of their archived source file."""

    data: pd.DataFrame
    source_file: str
    sha256: str


def _localize_bar_starts(
    raw_ts: pd.Series,
    *,
    timezone: str,
) -> pd.Series:
    try:
        return raw_ts.dt.tz_localize(
            timezone,
            ambiguous="infer",
            nonexistent="shift_forward",
        )
    except AmbiguousTimeError:
        # Sparse files can omit one side of the fallback hour, so pandas cannot infer DST.
        # In that case use the later standard-time interpretation.
        return raw_ts.dt.tz_localize(
            timezone,
            ambiguous=False,
            nonexistent="shift_forward",
        )


@dataclass(frozen=True)
class FirstRateBarsConfig:
    """Resolved configuration for local First Rate raw 5-minute bars."""

    fx_source_dir: Path | None = None
    crypto_source_dir: Path | None = None
    index_source_dir: Path | None = None
    source_timezone: str = "America/New_York"
    bar_minutes: int = 5

    def __post_init__(self) -> None:
        if self.bar_minutes <= 0:
            raise ValueError("bar_minutes must be positive")

    @classmethod
    def from_base_dir(
        cls,
        base_dir: str | Path,
        *,
        source_timezone: str = "America/New_York",
        bar_minutes: int = 5,
    ) -> "FirstRateBarsConfig":
        base_path = Path(base_dir).expanduser().resolve()
        return cls(
            fx_source_dir=_maybe_dir(base_path / "fx_contract_price_5m"),
            crypto_source_dir=_maybe_dir(base_path / "crypto_contract_price_5m"),
            index_source_dir=_maybe_dir(base_path / "index_level_5m"),
            source_timezone=source_timezone,
            bar_minutes=bar_minutes,
        )

    def dataset_roots(self) -> dict[str, Path]:
        roots: dict[str, Path] = {}
        for dataset, spec in RAW_BAR_DATASET_SPECS.items():
            path = getattr(self, spec.config_attr)
            if path is None:
                continue
            resolved = Path(path).expanduser().resolve()
            if not resolved.exists():
                raise FileNotFoundError(
                    f"Configured First Rate bar directory does not exist for {dataset}: {resolved}"
                )
            if not resolved.is_dir():
                raise ValueError(
                    f"Configured First Rate bar path is not a directory for {dataset}: {resolved}"
                )
            roots[dataset] = resolved

        if not roots:
            raise ValueError(
                "No First Rate raw bar directories configured. "
                "Set at least one of fx_source_dir, crypto_source_dir, or index_source_dir."
            )
        return roots


class FirstRateBarsAdapter(SourceAdapterBase):
    """Read local First Rate 5-minute text files through the SourceAdapter API."""

    source_name = "first_rate_bars"

    def __init__(self, config: FirstRateBarsConfig) -> None:
        self.config = config
        self._dataset_roots = config.dataset_roots()
        self.datasets = frozenset(self._dataset_roots.keys())
        self._entity_files = {
            dataset: self._discover_entity_files(root)
            for dataset, root in self._dataset_roots.items()
        }

    def list_entities(self, dataset: str) -> list[str]:
        if dataset not in self._entity_files:
            raise KeyError(f"Unsupported First Rate bar dataset: {dataset}")
        return sorted(self._entity_files[dataset].keys())

    def describe(self, dataset: str) -> DatasetContract:
        if dataset not in self.datasets:
            raise KeyError(f"Unsupported First Rate bar dataset: {dataset}")
        columns = {"source_file", "bar_start_utc", "bar_end_utc", "open", "high", "low", "close"}
        if RAW_BAR_DATASET_SPECS[dataset].layout != "ohlc":
            columns.add("volume")
        return DatasetContract(
            columns=frozenset(columns), result_kind="observations", entity_discovery="catalog",
        )

    def fetch(
        self,
        query: Query,
        *,
        max_staleness: timedelta | None = None,
        policy: FetchPolicy | None = None,
    ) -> FetchResult:
        contract = self.describe(query.table)
        contract.validate_query(query)
        resolved_policy = resolve_fetch_policy(policy, max_staleness)
        if resolved_policy.max_age is not None:
            raise UnsupportedOperationError("Local bar files have no acquisition age; use refresh")
        if resolved_policy.cache_mode == "refresh":
            self._read_entity_frame.cache_clear()
            self._entity_files[query.table] = self._discover_entity_files(self._dataset_roots[query.table])

        entity_files = self._entity_files[query.table]
        entities = (
            list(dict.fromkeys(str(entity) for entity in query.entities))
            if query.entities is not None
            else sorted(entity_files.keys())
        )

        frames: list[pd.DataFrame] = []
        acquisitions = []
        for entity in entities:
            path = entity_files.get(entity)
            if path is None:
                continue
            frame = self._read_entity_frame(query.table, entity, path)
            acquisitions.append(AcquisitionMetadata(entity=entity, start=query.start, end=query.end))
            if query.start is not None:
                frame = frame[frame["available_at_utc"] >= query.start]
            if query.end is not None:
                frame = frame[frame["available_at_utc"] <= query.end]
            if not frame.empty:
                frames.append(frame)

        if frames:
            df = pd.concat(frames, ignore_index=True)
            df = df.sort_values(["symbol", "available_at_utc"]).reset_index(drop=True)
        else:
            df = pd.DataFrame(columns=["symbol", "available_at_utc", *sorted(contract.columns)])

        df = df.rename(columns={"symbol": "series_key", "available_at_utc": "obs_date"})
        keep = ["series_key", "obs_date"]
        if query.columns:
            for column in query.columns:
                if column in df.columns and column not in keep:
                    keep.append(column)
        else:
            keep.extend(column for column in df.columns if column not in keep)

        return FetchResult(
            data=df[keep].copy(),
            source=self.source_name,
            dataset=query.table,
            is_pit=False,
            cached_at=None,
            result_kind="observations",
            requested_entities=tuple(query.entities) if query.entities is not None else None,
            acquisitions=tuple(acquisitions),
        )

    def read_fx_close_marks(
        self,
        pair: str,
        *,
        bar_starts: Sequence[time],
        start: date | None = None,
        end: date | None = None,
    ) -> FirstRateCloseMarks:
        """Read exact local FX bar starts and expose their close availability in UTC.

        Date bounds are inclusive on the source calendar. Missing requested
        bars stay absent. This reads the archived file without caching full
        intraday histories and returns the SHA-256 of the corresponding bytes.
        """
        if not bar_starts or any(t.tzinfo is not None or t.microsecond for t in bar_starts):
            raise ValueError("Provide local bar-start clocks at whole-second precision")
        clocks = {t.isoformat() for t in bar_starts}
        if len(clocks) != len(bar_starts) or (start is not None and end is not None and start > end):
            raise ValueError("Provide unique bar-start clocks and ordered date bounds")
        files = self._entity_files.get("fx.contract_price_5m", {})
        if pair not in files:
            raise FileNotFoundError(f"First Rate FX archive has no source for {pair}")
        path = files[pair]
        identity = _file_identity(path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)

        raw = read_bar_text(
            path, time_columns=["trade_date", "trade_time"],
            value_columns=["open", "high", "low", "close", "volume"],
        )
        if _file_identity(path) != identity:
            raise ValueError(f"First Rate archive changed during read: {path}")
        raw = raw.loc[raw["trade_time"].astype(str).str.strip().isin(clocks)]
        starts = _fx_raw_starts(raw)
        if starts.isna().any():
            raise ValueError(f"Found unparsable timestamps in {path}")
        mask = pd.Series(True, index=starts.index)
        if start is not None:
            mask &= starts.dt.normalize().ge(pd.Timestamp(start))
        if end is not None:
            mask &= starts.dt.normalize().le(pd.Timestamp(end))
        starts = starts.loc[mask]
        local = _localize_bar_starts(starts, timezone=self.config.source_timezone)
        utc = local.dt.tz_convert("UTC")
        if utc.duplicated().any():
            raise ValueError(f"Duplicate close timestamps in {path}")
        frame = pd.DataFrame({
            "bar_start_local": local,
            "bar_start_utc": utc,
            "available_at_utc": utc + pd.Timedelta(minutes=self.config.bar_minutes),
            "close": raw.loc[mask, "close"].astype(float),
        })
        return FirstRateCloseMarks(frame.sort_values("bar_start_utc").reset_index(drop=True),
                                   path.name, digest.hexdigest())

    def _discover_entity_files(self, source_dir: Path) -> dict[str, Path]:
        entity_files: dict[str, Path] = {}
        for path in sorted(source_dir.glob(f"*{_FULL_FILE_SUFFIX}")):
            entity = path.name[: -len(_FULL_FILE_SUFFIX)]
            entity_files[entity] = path
        return entity_files

    @lru_cache(maxsize=512)
    def _read_entity_frame(self, dataset: str, entity: str, path: Path) -> pd.DataFrame:
        spec = RAW_BAR_DATASET_SPECS[dataset]
        value_columns = ["open", "high", "low", "close"]
        if spec.layout != "ohlc":
            value_columns.append("volume")

        if spec.layout == "fx_ohlcv":
            raw = read_bar_text(
                path,
                time_columns=["trade_date", "trade_time"],
                value_columns=value_columns,
            )
            raw_ts = _fx_raw_starts(raw)
        else:
            raw = read_bar_text(path, time_columns=["timestamp"], value_columns=value_columns)
            raw_ts = pd.to_datetime(raw["timestamp"], errors="coerce")

        if raw.empty:
            return pd.DataFrame({
                "symbol": pd.Series(dtype="str"),
                "available_at_utc": pd.DatetimeIndex([], tz="UTC"),
            })
        if raw_ts.isna().any():
            raise ValueError(f"Found unparsable timestamps in {path}")

        bar_start_local = _localize_bar_starts(raw_ts, timezone=self.config.source_timezone)
        bar_start_utc = bar_start_local.dt.tz_convert("UTC")
        if bar_start_utc.duplicated().any():
            raise ValueError(f"Duplicate timestamps found in {path}")
        frame = pd.DataFrame(
            {
                "symbol": entity,
                "source_file": path.name,
                "bar_start_utc": bar_start_utc,
            }
        )
        frame["bar_end_utc"] = frame["bar_start_utc"] + pd.Timedelta(minutes=self.config.bar_minutes)
        frame["available_at_utc"] = frame["bar_end_utc"]

        for column in value_columns:
            frame[column] = raw[column]

        return frame.sort_values("available_at_utc").reset_index(drop=True)


def build_first_rate_bars_context(
    config: FirstRateBarsConfig,
    *,
    calendars: Mapping[str, TradingCalendar] | None = None,
    store: Store | None = None,
    source_name: str = "first_rate_bars",
) -> DataContext:
    """Build a DataContext for locally mounted First Rate 5-minute bar directories."""

    adapter = FirstRateBarsAdapter(config)
    return DataContext(
        sources={},
        calendars=dict(calendars or {}),
        store=store,
        adapters={source_name: adapter},
        default_sources={dataset: source_name for dataset in adapter.datasets},
    )
