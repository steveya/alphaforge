"""Bounded commit history for exact-timestamp release acquisitions."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from ..data.types import FetchResult
from ..pit._selection import PITSelectionRequest, PITSelectionResult, RecordedStoreVersion
from ..pit.accessor import PITAccessor, _pit_write_transaction
from ..pit.exceptions import PITContractError
from ..pit.ingestion import _prepare_fetch_result
from .replay import (
    DatasetReplayStore,
    PITReplayBounds,
    ReplayError,
    _capture_rows,
    _fresh_pit,
    _json_bytes,
    _select_frozen_rows,
    _utc,
)

_TABLE = "pit_recorded_versions"
_CREATE_HISTORY = f"""
CREATE TABLE IF NOT EXISTS {_TABLE} (
    sequence BIGINT PRIMARY KEY,
    version_id VARCHAR NOT NULL UNIQUE,
    manifest BLOB NOT NULL,
    rows BLOB NOT NULL,
    application_key VARCHAR UNIQUE
)
"""
_VERSION_METADATA = "sequence, version_id, manifest"
_VERSION_FIELDS = f"{_VERSION_METADATA}, rows"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


@dataclass(frozen=True)
class _VersionRecord:
    version: RecordedStoreVersion
    manifest: dict[str, Any]
    data: bytes

    @classmethod
    def read(cls, row: tuple[int, str, bytes, bytes]) -> _VersionRecord:
        sequence, version_id, document, data = row
        if _digest(document) != version_id:
            raise ReplayError("Recorded version manifest failed digest verification")
        try:
            manifest = json.loads(document)
            lineage_id = manifest["lineage_id"]
            if manifest["format_version"] != 1 or manifest["sequence"] != sequence or not lineage_id:
                raise ValueError("invalid recorded version metadata")
        except (ValueError, KeyError, TypeError) as exc:
            raise ReplayError("Invalid recorded version manifest") from exc
        return cls(RecordedStoreVersion(lineage_id, version_id, sequence), manifest, data)

    @property
    def bounds(self) -> PITReplayBounds:
        return PITReplayBounds(**self.manifest["bounds"])

    def rows(self) -> pa.Table:
        if _digest(self.data) != self.manifest["rows_sha256"]:
            raise ReplayError("Recorded version rows failed digest verification")
        try:
            return pa.ipc.open_stream(self.data).read_all()
        except (OSError, ValueError) as exc:
            raise ReplayError("Recorded version rows are unreadable") from exc


@dataclass(frozen=True)
class _Application:
    key: str
    fingerprint: str
    frame: pd.DataFrame


def _prepare_application(result: FetchResult, mapping: Mapping[str, str] | None) -> _Application:
    if result.availability_precision != "timestamp":
        raise PITContractError("Recorded PIT ingestion requires exact timestamp availability.")
    if len(result.acquisitions) != 1 or result.acquisitions[0].manifest is None:
        raise PITContractError("Recorded PIT ingestion requires one acquisition manifest.")
    acquisition = result.acquisitions[0]
    manifest = acquisition.manifest
    assert manifest is not None
    if (
        (manifest.source, manifest.dataset) != (result.source, result.dataset)
        or (manifest.result_kind, manifest.availability_basis, manifest.availability_precision)
        != ("revisions", "release", "timestamp")
        or manifest.manifest_version != 1
        or not manifest.acquisition_id.strip()
        or not manifest.configured_source_id.strip()
        or not _is_digest(manifest.payload_sha256)
    ):
        raise PITContractError("Acquisition manifest conflicts with the release-backed input.")
    frame = _prepare_fetch_result(result, series_key_map=mapping)
    if frame.empty or frame["series_key"].nunique() != 1:
        raise PITContractError("Recorded PIT ingestion requires a nonempty single-series slice.")
    original = result.data["series_key"].iloc[0]
    if (
        not (acquisition.entity is None or acquisition.entity == original)
        or original not in manifest.observed_entities
        or manifest.row_count < len(frame)
        or manifest.observed_start is None
        or manifest.observed_end is None
        or frame["obs_date"].min() < _utc(manifest.observed_start)
        or frame["obs_date"].max() > _utc(manifest.observed_end)
    ):
        raise PITContractError("The acquisition manifest does not cover the supplied input slice.")

    keys = []
    evidence = []
    for row in frame.sort_values(["obs_date", "asof_utc"]).to_dict(orient="records"):
        key = [row["series_key"], row["obs_date"].isoformat(), row["asof_utc"].isoformat()]
        keys.append(key)
        release = row.get("release_time_utc")
        if pd.notna(release) and _utc(release) != row["asof_utc"]:
            raise PITContractError("The original release instant differs from its exact availability.")
        revision = row.get("revision_id")
        evidence.append({
            "value": float(row["value"]),
            "source": str(row["source"]),
            "revision_id": None if pd.isna(revision) else str(revision),
            "release_time_utc": None if pd.isna(release) else row["asof_utc"].isoformat(),
            "source_meta": json.loads(row["meta_json"]).get("source_meta"),
        })
    if frame.duplicated(["series_key", "obs_date", "asof_utc"]).any():
        raise PITContractError("Multiple logical releases use the same durable key.")
    identity = _digest(_json_bytes({"acquisition_id": manifest.acquisition_id, "cells": keys, "entity": original}))
    fingerprint = _digest(_json_bytes({"receipt": manifest.to_dict(), "cells": evidence}))
    return _Application(identity, fingerprint, frame)


def _logical_release(raw: str | None, revision: str | None) -> tuple[str, ...] | None:
    try:
        info = json.loads(raw or "")["fetch_result"]
        if (info["availability_basis"], info["availability_precision"]) != ("release", "timestamp"):
            return None
        manifest = info["acquisitions"][0]["manifest"]
        return (
            info["source"], info["dataset"], info["original_series_key"], manifest["configured_source_id"],
            _utc(info["source_asof_utc"]).isoformat(), revision or "",
        )
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None


def _check_projection(rows: pa.Table, incoming: pd.DataFrame) -> None:
    target = incoming["series_key"].iloc[0]
    existing = {}
    source_bindings = set()
    for row in rows.filter(pc.equal(rows["series_key"], target)).to_pylist():
        identity = _logical_release(row["meta_json"], row["revision_id"])
        cell = pd.Timestamp(row["obs_date"], tz="UTC"), pd.Timestamp(row["asof_utc"], tz="UTC")
        existing[cell] = identity
        if identity is not None:
            source_bindings.add(identity[:4])
    for row in incoming.itertuples(index=False):
        revision = getattr(row, "revision_id", None)
        identity = _logical_release(row.meta_json, None if pd.isna(revision) else str(revision))
        assert identity is not None
        cell = row.obs_date, row.asof_utc
        if (source_bindings and source_bindings != {identity[:4]}) or (
            cell in existing and existing[cell] != identity
        ):
            raise PITContractError("Cannot replace a distinct or unverified logical release at the durable key.")


class PITRecordedHistory:
    """One local DuckDB lineage of immutable bounded PIT commits."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path).resolve()

    @contextmanager
    def _connect(self, *, create: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
        if not create and not self._path.is_file():
            raise ReplayError("Recorded PIT history is unavailable")
        with duckdb.connect(str(self._path)) as conn:
            yield conn

    def adopt(self, archive: DatasetReplayStore, pin: str) -> RecordedStoreVersion:
        """Use a verified archive pin as sequence zero, keeping legacy gaps."""
        bounds, rows = archive._read_pit(pin)
        with self._connect(create=True) as conn, _pit_write_transaction(conn):
            conn.execute(_CREATE_HISTORY)
            prior = conn.execute(f"SELECT {_VERSION_FIELDS} FROM {_TABLE} WHERE sequence = 0").fetchone()
            if prior is not None:
                existing = _VersionRecord.read(prior)
                if existing.manifest["baseline_pin"] != pin:
                    raise ReplayError("This recorded history already has a different baseline")
                existing.rows()
                return existing.version
            metadata = {
                "lineage_id": uuid4().hex, "sequence": 0, "previous_version": None,
                "baseline_pin": pin, "bounds": bounds._json(), "application": None,
            }
            return self._publish(conn, metadata, rows)

    def apply(
        self, result: FetchResult, *, previous_version: str, series_key_map: Mapping[str, str] | None = None,
    ) -> RecordedStoreVersion:
        """Accept an exact release application against the caller's expected head."""
        if not _is_digest(previous_version):
            raise ReplayError("An application requires an exact previous version ID")
        application = _prepare_application(result, series_key_map)
        frame = application.frame
        with self._connect() as conn, _pit_write_transaction(conn):
            retry = conn.execute(
                f"SELECT {_VERSION_FIELDS} FROM {_TABLE} WHERE application_key = ?", [application.key],
            ).fetchone()
            if retry is not None:
                accepted = _VersionRecord.read(retry)
                if accepted.manifest["application"]["fingerprint"] != application.fingerprint:
                    raise ReplayError("Recorded application evidence conflicts with the accepted input")
                accepted.rows()
                return accepted.version

            head_row = conn.execute(f"SELECT {_VERSION_FIELDS} FROM {_TABLE} ORDER BY sequence DESC LIMIT 1").fetchone()
            if head_row is None or head_row[1] != previous_version:
                raise ReplayError("Recorded PIT history advanced or the expected version is unavailable")
            head = _VersionRecord.read(head_row)
            scope = head.bounds
            if not scope._contains(PITReplayBounds(
                (frame["series_key"].iloc[0],), frame["obs_date"].min(), frame["obs_date"].max(), frame["asof_utc"].max(),
            )):
                raise ReplayError("Accepted rows exceed the recorded version scope")

            state = head.rows()
            _check_projection(state, frame)
            with _fresh_pit(state) as staged:
                staged.upsert_pit_observations(frame, strict=True)
                rows = _capture_rows(staged, scope)
            metadata = {
                "lineage_id": head.version.lineage_id, "sequence": head.version.sequence + 1,
                "previous_version": head.version.version_id, "baseline_pin": head.manifest["baseline_pin"],
                "bounds": scope._json(), "application": {"key": application.key, "fingerprint": application.fingerprint},
            }
            return self._publish(conn, metadata, rows)

    def list_versions(
        self, *, start_sequence: int | None = None, end_sequence: int | None = None,
    ) -> tuple[RecordedStoreVersion, ...]:
        """List commit identities in ascending order within an inclusive sequence range."""
        start = 0 if start_sequence is None else start_sequence
        end = (1 << 63) - 1 if end_sequence is None else end_sequence
        if not 0 <= start <= end < 1 << 63:
            raise ReplayError("Recorded version sequence bounds are invalid")
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_VERSION_METADATA}, ''::BLOB FROM {_TABLE} WHERE sequence BETWEEN ? AND ? ORDER BY sequence",
                [start, end],
            ).fetchall()
        return tuple(_VersionRecord.read(row).version for row in rows)

    def select_slices(self, version_id: str, requests: Sequence[PITSelectionRequest]) -> PITSelectionResult:
        """Resolve one exact recorded version and read it with verified provenance."""
        if not _is_digest(version_id):
            raise ReplayError("A recorded version must be selected by exact ID")
        resolved = PITAccessor._resolve_selection_requests(requests)
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_VERSION_FIELDS} FROM {_TABLE} WHERE version_id = ?", [version_id],
            ).fetchone()
        if row is None:
            raise ReplayError(f"Recorded version {version_id} is unavailable")
        state = _VersionRecord.read(row)
        return _select_frozen_rows(state.rows(), state.bounds, resolved, recorded_version=state.version)

    @staticmethod
    def _publish(conn: duckdb.DuckDBPyConnection, metadata: dict[str, Any], rows: pa.Table) -> RecordedStoreVersion:
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, rows.schema) as writer:
            writer.write_table(rows)
        data = sink.getvalue().to_pybytes()
        document = _json_bytes({**metadata, "format_version": 1, "rows_sha256": _digest(data)})
        version_id = _digest(document)
        application = metadata["application"]
        conn.execute(
            f"INSERT INTO {_TABLE} VALUES (?, ?, ?, ?, ?)",
            [metadata["sequence"], version_id, document, data, application["key"] if application else None],
        )
        return RecordedStoreVersion(metadata["lineage_id"], version_id, metadata["sequence"])
