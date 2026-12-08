"""Versioned receipts for acquired payloads and their observed coverage."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Literal
from uuid import uuid4

import pandas as pd

from .contracts import AvailabilityBasis, AvailabilityPrecision, ResultKind
from .query import Query

PayloadKind = Literal["http_response", "normalized_parquet", "published_parquet"]
Retention = Literal["replaceable_cache", "current_publication", "none"]


def configured_source_id(*settings: str) -> str:
    """Identify a provider configuration without persisting its settings."""
    return hashlib.sha256(json.dumps(settings).encode()).hexdigest()


@dataclass(frozen=True)
class AcquisitionManifest:
    """Evidence about one acquisition. All timestamps are ISO 8601 UTC."""

    acquisition_id: str
    source: str
    dataset: str
    configured_source_id: str
    acquired_at_utc: str
    payload_kind: PayloadKind
    payload_sha256: str
    parser_version: str
    schema_version: int
    result_kind: ResultKind
    availability_basis: AvailabilityBasis
    availability_precision: AvailabilityPrecision
    requested_start: str | None
    requested_end: str | None
    requested_asof: str | None
    requested_entities: tuple[str, ...] | None
    observed_start: str | None
    observed_end: str | None
    observed_entities: tuple[str, ...]
    row_count: int
    units: tuple[tuple[str, str], ...]
    retention: Retention
    manifest_version: int = 1

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, serialized: str) -> AcquisitionManifest:
        return cls.from_dict(json.loads(serialized))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AcquisitionManifest:
        fields = payload.copy()
        if fields.get("manifest_version") != 1:
            raise ValueError("Unsupported acquisition manifest version")
        if fields["requested_entities"] is not None:
            fields["requested_entities"] = tuple(fields["requested_entities"])
        fields["observed_entities"] = tuple(fields["observed_entities"])
        fields["units"] = tuple(tuple(unit) for unit in fields["units"])
        return cls(**fields)


def _iso_utc(value: pd.Timestamp | None) -> str | None:
    return value.isoformat() if value is not None and pd.notna(value) else None


def build_acquisition_manifest(
    frame: pd.DataFrame,
    *,
    source: str,
    query: Query,
    configuration: str,
    acquired_at: pd.Timestamp,
    payload_sha256: str,
    payload_kind: PayloadKind,
    parser_version: str,
    result_kind: ResultKind,
    retention: Retention,
    availability_basis: AvailabilityBasis = "none",
    availability_precision: AvailabilityPrecision = "none",
    units: tuple[tuple[str, str], ...] = (),
    acquisition_id: str | None = None,
    schema_version: int = 1,
    obs_col: str = "obs_date",
    entity_col: str = "series_key",
) -> AcquisitionManifest:
    """Record the request and the actual rows before projection."""
    if pd.isna(acquired_at) or acquired_at.tzinfo is None:
        raise ValueError("Acquisition time must be timezone-aware")

    start, end = None, None
    entities: tuple[str, ...] = ()
    if len(frame):
        dates = pd.to_datetime(frame[obs_col], utc=True, format="mixed")
        start, end = _iso_utc(dates.min()), _iso_utc(dates.max())
        entities = tuple(sorted({str(entity) for entity in frame[entity_col].dropna()}))
    return AcquisitionManifest(
        acquisition_id=acquisition_id if acquisition_id is not None else uuid4().hex,
        source=source,
        dataset=query.table,
        configured_source_id=configuration,
        acquired_at_utc=acquired_at.tz_convert("UTC").isoformat(),
        payload_kind=payload_kind,
        payload_sha256=payload_sha256,
        parser_version=parser_version,
        schema_version=schema_version,
        result_kind=result_kind,
        availability_basis=availability_basis,
        availability_precision=availability_precision,
        requested_start=_iso_utc(query.start),
        requested_end=_iso_utc(query.end),
        requested_asof=_iso_utc(query.asof),
        requested_entities=tuple(query.entities) if query.entities is not None else None,
        observed_start=start,
        observed_end=end,
        observed_entities=entities,
        row_count=len(frame),
        units=units,
        retention=retention,
    )
