"""Explicit promotion of release-backed acquisitions into durable PIT history."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from typing import TYPE_CHECKING, Literal, Mapping

import pandas as pd

from .exceptions import PITContractError, PITValidationError
from .validation import validate_pit_observations

if TYPE_CHECKING:
    from alphaforge.data.types import FetchResult

    from .accessor import PITAccessor


def _iso_timestamp(value: object) -> str | None:
    if value is None:
        return None
    return pd.to_datetime(value, utc=True).isoformat()


def ingest_fetch_result(
    pit: PITAccessor,
    result: FetchResult,
    *,
    series_key_map: Mapping[str, str] | None = None,
    date_availability: Literal["reject", "next_day"] = "reject",
) -> int:
    """Validate and persist a complete acquisition of release-backed revisions.

    The default series mapping is identity. An explicit mapping must cover every
    input series and cannot merge distinct series. Selected snapshots, legacy
    unknown results, and partial acquisitions cannot establish durable release
    history and are rejected. Date-only releases require ``next_day`` explicitly;
    their conservative availability is the following UTC midnight, with the
    original date retained in lineage. Raw strict-ingestion rules remain intact.

    Returns the number of rows submitted to the idempotent PIT upsert. No source
    fetch or cache mutation occurs, and the input frame is not modified.
    """
    frame = _prepare_fetch_result(result, series_key_map=series_key_map, date_availability=date_availability)
    if not frame.empty:
        pit.upsert_pit_observations(frame, strict=True)
    return len(frame)


def _prepare_fetch_result(
    result: FetchResult,
    *,
    series_key_map: Mapping[str, str] | None = None,
    date_availability: Literal["reject", "next_day"] = "reject",
) -> pd.DataFrame:
    if (result.result_kind != "revisions" or result.availability_basis != "release"
            or not result.is_pit):
        raise PITContractError("Durable ingestion requires release-backed revisions, not snapshots or unknown results.")
    if not result.complete:
        raise PITContractError("Partial fetch results cannot be ingested as complete PIT history.")
    if not result.source.strip() or not result.dataset.strip():
        raise PITContractError("Durable ingestion requires source and dataset provenance.")
    if result.availability_precision not in {"date", "timestamp"}:
        raise PITContractError("Durable ingestion requires declared availability precision.")
    if date_availability not in {"reject", "next_day"}:
        raise PITContractError("date_availability must be 'reject' or 'next_day'.")
    if result.availability_precision == "date" and date_availability == "reject":
        raise PITContractError("Date-only releases require explicit date_availability='next_day'.")

    frame = result.data.copy(deep=True)
    if not frame.columns.is_unique:
        raise PITContractError("Ingestion requires unique column names.")
    required = {"series_key", "obs_date", "asof_utc", "value"}
    missing = required - set(frame.columns)
    if missing:
        raise PITContractError(f"Ingestion is missing required columns: {sorted(missing)}")
    if frame.empty:
        return frame
    if not frame["series_key"].map(lambda key: isinstance(key, str) and bool(key.strip())).all():
        raise PITContractError("Ingestion requires nonempty string series keys.")
    original_keys = frame["series_key"].copy()
    keys = list(original_keys.unique())
    mapping = {key: key for key in keys} if series_key_map is None else dict(series_key_map)
    if set(keys) - set(mapping):
        raise PITContractError("Series mapping must cover every input series key.")
    targets = [mapping[key] for key in keys]
    if any(not isinstance(key, str) or not key.strip() for key in targets):
        raise PITContractError("Series mapping targets must be nonempty strings.")
    if len(set(targets)) != len(targets):
        raise PITContractError("Series mapping cannot merge distinct source series.")
    frame["series_key"] = original_keys.map(mapping)

    # Validate timestamp precision before normalization so timezone omissions are
    # errors, rather than silently fabricated UTC release instants.
    if result.availability_precision == "timestamp":
        report = validate_pit_observations(frame)
        if report.has_errors:
            raise PITValidationError(report.to_error_message())
    source_asofs = pd.to_datetime(frame["asof_utc"], utc=True, format="mixed")
    if result.availability_precision == "date":
        if (source_asofs != source_asofs.dt.normalize()).any():
            raise PITContractError("Date precision requires UTC date labels, not intraday timestamps.")
        frame["asof_utc"] = source_asofs + pd.Timedelta(days=1)
    else:
        frame["asof_utc"] = source_asofs
    frame["obs_date"] = pd.to_datetime(frame["obs_date"], utc=True, format="mixed")
    try:
        frame["value"] = pd.to_numeric(frame["value"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise PITValidationError("PIT values must be numeric.") from exc
    if not frame["value"].map(lambda value: pd.notna(value) and math.isfinite(value)).all():
        raise PITValidationError("PIT values must be finite and non-null.")

    if "source" in frame:
        frame["source"] = frame["source"].fillna(result.source)
    else:
        frame["source"] = result.source

    lineage: list[str] = []
    upstream_metadata = frame.get("meta_json", pd.Series(None, index=frame.index, dtype="object"))
    for original_key, source_asof, upstream in zip(original_keys, source_asofs, upstream_metadata, strict=True):
        payload: dict[str, object] = {}
        if upstream is not None and not pd.isna(upstream):
            try:
                payload["source_meta"] = json.loads(upstream)
            except (TypeError, ValueError) as exc:
                raise PITContractError("Source meta_json must contain valid JSON.") from exc
        acquisitions = []
        for item in result.acquisitions:
            if item.entity is not None and item.entity != original_key:
                continue
            acquisition = asdict(item)
            for field in ("start", "end", "asof", "cached_at"):
                acquisition[field] = _iso_timestamp(acquisition[field])
            acquisitions.append(acquisition)
        payload["fetch_result"] = {
            "source": result.source,
            "adapter_name": result.adapter_name,
            "dataset": result.dataset,
            "original_series_key": original_key,
            "result_kind": result.result_kind,
            "availability_basis": result.availability_basis,
            "availability_precision": result.availability_precision,
            "source_asof_utc": source_asof.isoformat(),
            "date_availability": date_availability,
            "cached_at": _iso_timestamp(result.cached_at),
            "acquisitions": acquisitions,
        }
        lineage.append(json.dumps(payload, sort_keys=True))
    frame["meta_json"] = lineage
    return frame
