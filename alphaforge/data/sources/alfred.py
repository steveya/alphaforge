"""Bounded date-precision revision periods from the ALFRED API."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from typing import Any

import pandas as pd
import requests

from ...pit.adapters.fred import FREDALFREDAdapter
from ..adapter import SourceAdapterBase
from ..cache_layer import record_adapter_acquisition
from ..contracts import (
    DataFetchError,
    DatasetContract,
    FetchPolicy,
    UnsupportedOperationError,
    resolve_fetch_policy,
)
from ..query import Query
from ..types import AcquisitionMetadata, FetchFailure, FetchResult

ALFRED_REVISIONS = "macro.alfred.revisions"
_COLUMNS = ["series_key", "obs_date", "asof_utc", "value", "meta_json"]


def _date_label(raw: str) -> date:
    value = date.fromisoformat(raw)
    if raw != value.isoformat():
        raise ValueError("Expected a provider YYYY-MM-DD date label")
    return value


def _revision_frame(
    series: str, periods: list[dict[str, Any]], start: date, end: date, through: date,
) -> pd.DataFrame:
    revisions: dict[tuple[date, date], tuple[date, float | None]] = {}
    for row in periods:
        obs = _date_label(row["date"])
        release = _date_label(row["realtime_start"])
        last_valid = min(_date_label(row["realtime_end"]), through)
        if not start <= obs <= end or release > last_valid:
            raise ValueError("ALFRED period is outside the requested bounds or reversed")
        value = None if row["value"] == "." else float(row["value"])
        if value is not None and (isinstance(row["value"], bool) or not math.isfinite(value)):
            raise ValueError("ALFRED value must be finite or the '.' missing marker")
        key = obs, release
        revision = last_valid, value
        if key in revisions and revisions[key] != revision:
            raise ValueError("Conflicting ALFRED rows for one observation and vintage")
        revisions[key] = revision

    rows = []
    previous_obs = None
    previous_end = None
    previous_value = None
    for (obs, release), (last_valid, value) in sorted(revisions.items()):
        if previous_end is not None:
            if obs == previous_obs and previous_end >= release:
                raise ValueError("Overlapping ALFRED validity periods")
            gap = (
                (release - previous_end).days > 1 if obs == previous_obs else previous_end < through
            )
            if previous_value is not None and gap:
                raise ValueError("ALFRED numeric validity ends without an explicit replacement")
        if value is not None or (obs == previous_obs and previous_value is not None):
            rows.append({
                "series_key": series, "obs_date": pd.Timestamp(obs),
                "asof_utc": pd.Timestamp(release), "value": value,
                "meta_json": json.dumps({
                    "realtime_start": release.isoformat(), "realtime_end": last_valid.isoformat(),
                    "vintage_through": through.isoformat(),
                }),
            })
        previous_obs, previous_end, previous_value = obs, last_valid, value
    if previous_end is not None and previous_value is not None and previous_end < through:
        raise ValueError("ALFRED numeric validity ends without an explicit replacement")
    return pd.DataFrame(rows, columns=_COLUMNS).astype({"value": "float64"})


class ALFREDRevisionAdapter(SourceAdapterBase):
    """Acquire revision dates for bounded observation windows through one vintage date."""

    source_name = "alfred"
    datasets = frozenset({ALFRED_REVISIONS})
    cache_namespace = "alfred:api:v1"

    def __init__(self, api_key: str | None = None) -> None:
        self._fred = FREDALFREDAdapter(api_key=api_key)

    def describe(self, dataset: str) -> DatasetContract:
        if dataset not in self.datasets:
            raise KeyError(f"ALFREDRevisionAdapter does not serve dataset '{dataset}'.")
        return DatasetContract(
            columns=frozenset(_COLUMNS), result_kind="revisions",
            availability_basis="release", availability_precision="date",
            supports_asof=True, requires_entities=True,
        )

    def fetch(
        self, query: Query, *, max_staleness: timedelta | None = None, policy: FetchPolicy | None = None,
    ) -> FetchResult:
        contract = self.describe(query.table)
        contract.validate_query(query)
        if any(t is None or t != t.normalize() for t in (query.start, query.end, query.asof)):
            raise ValueError("ALFRED requires UTC date labels for start, end, and asof")
        assert query.start is not None and query.end is not None and query.asof is not None
        start, end, through = query.start.date(), query.end.date(), query.asof.date()
        resolved = resolve_fetch_policy(policy, max_staleness)
        if resolved.max_age is not None or resolved.cache_mode == "allow_stale":
            raise UnsupportedOperationError("ALFRED revisions use fresh acquisitions without a cache")

        frames = []
        acquisitions = []
        failures = []
        entities = tuple(dict.fromkeys(query.entities or ()))
        for series in entities:
            try:
                periods = self._fred.fetch_revision_periods(series, start=start, end=end, through=through)
                frame = _revision_frame(series, periods, start, end, through)
            except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
                message = "ALFRED revision acquisition failed"
                if not resolved.allow_partial:
                    if isinstance(exc, requests.RequestException):
                        raise DataFetchError(self.source_name, series, message) from None
                    raise DataFetchError(self.source_name, series, message) from exc
                failures.append(FetchFailure(series, message, type(exc).__name__))
                continue
            manifest = record_adapter_acquisition(
                frame, query=query, source=self.source_name, namespace=self.cache_namespace,
                contract=contract, parser_version="alfred-revisions:1",
                acquired_at=pd.Timestamp.now(tz="UTC"), cache=None, series_key=series,
            )
            acquisitions.append(AcquisitionMetadata(
                entity=series, start=query.start, end=query.end, asof=query.asof,
                cache_namespace=self.cache_namespace, manifest=manifest,
            ))
            frames.append(frame)

        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=_COLUMNS)
        combined = combined.sort_values(_COLUMNS[:3], kind="stable", ignore_index=True)
        return FetchResult(
            data=contract._project_result(combined, query), source=self.source_name,
            dataset=query.table, is_pit=True, cached_at=None, result_kind="revisions",
            availability_basis="release", availability_precision="date",
            requested_entities=entities, failures=tuple(failures), acquisitions=tuple(acquisitions),
        )
