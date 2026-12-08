"""SourceAdapter for persisted First Rate Data futures artifacts."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import BinaryIO, Optional

import pandas as pd
import pyarrow.parquet as pq

from ..data.acquisition import AcquisitionManifest
from ..data.adapter import SourceAdapterBase
from ..data.contracts import (
    DatasetContract,
    FetchPolicy,
    UnsupportedOperationError,
    resolve_fetch_policy,
)
from ..data.query import Query
from ..data.types import AcquisitionMetadata, FetchResult
from ._publication import _ACQUISITION_PATH, parquet_sha256, read_artifacts

DATASET_SPECS = {
    "futures.contract_5m_sparse": {
        "dir": "contract_5m_sparse",
        "entity_col": "contract_id",
        "time_col": "available_at_utc",
    },
    "futures.contract_5m_dense": {
        "dir": "contract_5m_dense",
        "entity_col": "contract_id",
        "time_col": "available_at_utc",
    },
    "futures.contract_eod": {
        "dir": "contract_eod",
        "entity_col": "contract_id",
        "time_col": "session_close_utc",
    },
    "futures.continuous_5m_execution": {
        "dir": "continuous_5m_execution",
        "entity_col": "root_symbol",
        "time_col": "available_at_utc",
    },
    "futures.continuous_eod_research": {
        "dir": "continuous_eod_research",
        "entity_col": "root_symbol",
        "time_col": "session_close_utc",
    },
}
_DATASET_PATHS = {dataset: Path(spec["dir"]) / "data.parquet" for dataset, spec in DATASET_SPECS.items()}
_MANIFEST_PATH = Path("manifests/entity_manifest.parquet")
_ROLL_SCHEDULE_PATH = Path("roll_schedules/data.parquet")
_ARTIFACT_PATHS = (*_DATASET_PATHS.values(), _ROLL_SCHEDULE_PATH, _MANIFEST_PATH, _ACQUISITION_PATH)

_OHLCV = ["open", "high", "low", "close", "volume"]
_BAR_COLUMNS = [
    "root_symbol", "contract_id", "venue", "source_file", "bar_start_utc", *_OHLCV,
    "bar_end_utc", "available_at_utc", "session_date", "session_close_utc",
]
_EOD_COLUMNS = [
    "root_symbol", "contract_id", "venue", "session_date", "session_open_utc",
    "session_close_utc", *_OHLCV, "bar_count", "observed_bar_count", "expected_bar_count",
    "is_partial_session",
]


def _artifact_columns(dataset: str) -> list[str]:
    if dataset == "futures.contract_5m_sparse":
        return list(_BAR_COLUMNS)
    if dataset == "futures.contract_5m_dense":
        return [*_BAR_COLUMNS, "is_synthetic_bar"]
    if dataset == "futures.continuous_5m_execution":
        return [*_BAR_COLUMNS, "is_synthetic_bar", "active_contract_id", "roll_flag"]
    if dataset == "futures.continuous_eod_research":
        return [*_EOD_COLUMNS, "active_contract_id", "roll_flag", "adjustment_factor",
                "cumulative_adjustment_factor", "raw_open", "raw_high", "raw_low", "raw_close"]
    if dataset == "futures.contract_eod":
        return list(_EOD_COLUMNS)
    raise KeyError(f"Unsupported futures dataset: {dataset}")


class FirstRateFuturesAdapter(SourceAdapterBase):
    """Read persisted local futures artifacts via the SourceAdapter protocol."""

    source_name = "first_rate_futures"
    datasets = frozenset(DATASET_SPECS.keys())

    def __init__(self, artifact_root: str | Path) -> None:
        self.artifact_root = Path(artifact_root).resolve()
        self._manifest_path = self.artifact_root / _MANIFEST_PATH

    def _columns(self, dataset: str, *, root_exists: bool) -> list[str]:
        spec = DATASET_SPECS.get(dataset)
        if spec is None:
            raise KeyError(f"Unsupported futures dataset: {dataset}")
        data_path = self.artifact_root / _DATASET_PATHS[dataset]
        stored_columns = pq.read_schema(data_path).names if root_exists and data_path.exists() else []
        columns = stored_columns or _artifact_columns(dataset)
        renames = {spec["entity_col"]: "series_key", spec["time_col"]: "obs_date"}
        return [renames.get(column, column) for column in columns]

    def describe(self, dataset: str) -> DatasetContract:
        with read_artifacts(self.artifact_root, _ARTIFACT_PATHS) as root_exists:
            return self._contract(self._columns(dataset, root_exists=root_exists))

    @staticmethod
    def _contract(columns: list[str]) -> DatasetContract:
        return DatasetContract(
            columns=frozenset(columns), result_kind="observations",
            entity_discovery="catalog",
        )

    def list_entities(self, dataset: str) -> list[str]:
        if dataset not in self.datasets:
            raise KeyError(f"Unsupported futures dataset: {dataset}")
        with read_artifacts(self.artifact_root, _ARTIFACT_PATHS) as root_exists:
            if not root_exists or not self._manifest_path.exists():
                return []
            manifest = pd.read_parquet(self._manifest_path)
        if manifest.empty:
            return []
        subset = manifest[manifest["dataset"] == dataset]
        if subset.empty:
            return []
        return subset["entity_id"].astype(str).sort_values().tolist()

    def fetch(
        self,
        query: Query,
        *,
        max_staleness: Optional[timedelta] = None,
        policy: FetchPolicy | None = None,
    ) -> FetchResult:
        with read_artifacts(self.artifact_root, _ARTIFACT_PATHS) as root_exists:
            stored_columns = self._columns(query.table, root_exists=root_exists)
            self._contract(stored_columns).validate_query(query)
            resolved = resolve_fetch_policy(policy, max_staleness)
            if resolved.max_age is not None:
                raise UnsupportedOperationError(
                    "Local futures artifacts have no acquisition timestamp; max_age is unsupported"
                )
            data_path = self.artifact_root / _DATASET_PATHS[query.table]
            acquired = root_exists and data_path.exists() and (query.entities is None or len(query.entities) > 0)
            df = pd.DataFrame()
            manifest = None
            if acquired:
                with data_path.open("rb") as handle:
                    df = pd.read_parquet(handle)
                    manifest = self._read_acquisition_manifest(query.table, handle)
        if not len(df.columns):
            # Versions before the empty-artifact schema fix wrote zero columns.
            df = pd.DataFrame(columns=stored_columns)
        else:
            df = self._select_observations(df, DATASET_SPECS[query.table], query)

        columns = query.columns if len(query.columns) else df.columns
        keep = list(dict.fromkeys(["series_key", "obs_date", *columns]))
        return FetchResult(
            data=df[keep].copy(),
            source=self.source_name,
            dataset=query.table,
            is_pit=False,
            cached_at=None,
            result_kind="observations",
            requested_entities=tuple(query.entities) if query.entities is not None else None,
            acquisitions=(AcquisitionMetadata(
                start=query.start, end=query.end, manifest=manifest,
            ),) if acquired else (),
        )

    def get_acquisition_manifest(self, dataset: str) -> AcquisitionManifest | None:
        """Read the receipt for the current publication, including empty datasets."""
        if dataset not in self.datasets:
            raise KeyError(f"Unsupported futures dataset: {dataset}")
        with read_artifacts(self.artifact_root, _ARTIFACT_PATHS) as root_exists:
            data_path = self.artifact_root / _DATASET_PATHS[dataset]
            if root_exists and data_path.is_file():
                with data_path.open("rb") as handle:
                    return self._read_acquisition_manifest(dataset, handle)
        return None

    def _read_acquisition_manifest(self, dataset: str, handle: BinaryIO) -> AcquisitionManifest | None:
        path = self.artifact_root / _ACQUISITION_PATH
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            manifest = AcquisitionManifest.from_dict(data[dataset])
        except (FileNotFoundError, AttributeError, KeyError, TypeError, ValueError):
            return None
        if (
            manifest.source != self.source_name or manifest.dataset != dataset
            or manifest.payload_sha256 != parquet_sha256(handle)
        ):
            return None
        return manifest

    @staticmethod
    def _select_observations(df: pd.DataFrame, spec: dict[str, str], query: Query) -> pd.DataFrame:
        entity_col = str(spec["entity_col"])
        time_col = str(spec["time_col"])
        if not df.empty:
            if query.entities is not None:
                df = df[df[entity_col].isin(query.entities)]
            if query.start is not None:
                df = df[df[time_col] >= query.start]
            if query.end is not None:
                df = df[df[time_col] <= query.end]
            df = df.sort_values([entity_col, time_col]).reset_index(drop=True)
        return df.rename(columns={entity_col: "series_key", time_col: "obs_date"})
