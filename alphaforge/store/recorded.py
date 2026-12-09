"""Bounded commit history for exact-timestamp release acquisitions."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import time_ns
from typing import Any, NoReturn
from uuid import uuid4

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from ..data.acquisition import AcquisitionManifest
from ..data.types import FetchResult
from ..pit._selection import PITSelectionRequest, PITSelectionResult, RecordedStoreVersion
from ..pit.accessor import PITAccessor, _pit_write_transaction
from ..pit.exceptions import PITContractError
from ..pit.ingestion import _prepare_fetch_result
from ._visibility import (
    PITVisibilityObservation,
    PITVisibilityResolution,
    publish_clock_fault,
    publish_observation,
    recorded_clock_high_water,
    resolve_recorded_visibility,
)
from .replay import (
    DatasetReplayStore,
    PITReplayBounds,
    ReplayError,
    _acquisition_ids,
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
    rows BLOB NOT NULL
)
"""
_VERSION_METADATA = "sequence, version_id, manifest"
_VERSION_FIELDS = f"{_VERSION_METADATA}, rows"
_MAX_SEQUENCE = (1 << 63) - 1
_VISIBILITY_PROBE_LOCK = Lock()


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
        version, manifest = _read_manifest((sequence, version_id, document))
        return cls(version, manifest, data)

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


def _read_manifest(row: tuple[int, str, bytes]) -> tuple[RecordedStoreVersion, dict[str, Any]]:
    sequence, version_id, document = row
    if _digest(document) != version_id:
        raise ReplayError("Recorded version manifest failed digest verification")
    try:
        manifest = json.loads(document)
        lineage_id = manifest["lineage_id"]
        previous = manifest["previous_version"]
        if (
            manifest["format_version"] != 1 or manifest["sequence"] != sequence
            or not isinstance(lineage_id, str) or not lineage_id
            or not _is_digest(manifest["baseline_pin"])
            or not _is_digest(manifest["rows_sha256"])
            or (previous is not None if sequence == 0 else not _is_digest(previous))
        ):
            raise ValueError("invalid recorded version metadata")
    except (ValueError, KeyError, TypeError) as exc:
        raise ReplayError("Invalid recorded version manifest") from exc
    return RecordedStoreVersion(lineage_id, version_id, sequence), manifest


def _require_lineage(
    record: tuple[RecordedStoreVersion, dict[str, Any]], root: tuple[RecordedStoreVersion, dict[str, Any]],
) -> None:
    version, manifest = record
    initial, baseline = root
    if (
        version.lineage_id != initial.lineage_id
        or manifest["baseline_pin"] != baseline["baseline_pin"]
        or manifest["bounds"] != baseline["bounds"]
    ):
        raise ReplayError("Recorded version does not belong to this lineage")


def _verified_history(
    conn: duckdb.DuckDBPyConnection, through: int = _MAX_SEQUENCE,
) -> tuple[tuple[RecordedStoreVersion, dict[str, Any]], ...]:
    try:
        rows = conn.execute(
            f"SELECT {_VERSION_METADATA} FROM {_TABLE} WHERE sequence <= ? ORDER BY sequence", [through],
        ).fetchall()
    except duckdb.CatalogException as exc:
        raise ReplayError("Recorded PIT history is unavailable") from exc
    if not rows or rows[0][0] != 0:
        raise ReplayError("Recorded PIT lineage baseline is unavailable")

    chain: list[tuple[RecordedStoreVersion, dict[str, Any]]] = []
    predecessor = None
    for sequence, row in enumerate(rows):
        record = _read_manifest(row)
        version, manifest = record
        if chain:
            _require_lineage(record, chain[0])
        if version.sequence != sequence or manifest["previous_version"] != predecessor:
            raise ReplayError("Recorded version predecessor is unavailable or divergent")
        predecessor = version.version_id
        chain.append(record)
    return tuple(chain)


def _read_version(conn: duckdb.DuckDBPyConnection, version_id: str) -> _VersionRecord:
    try:
        rows = conn.execute(
            f"SELECT {_VERSION_FIELDS} FROM {_TABLE} WHERE version_id = ?", [version_id],
        ).fetchall()
    except duckdb.CatalogException as exc:
        raise ReplayError("Recorded PIT history is unavailable") from exc
    if not rows:
        raise ReplayError(f"Recorded version {version_id} is unavailable")
    return _VersionRecord.read(rows[0])


@dataclass(frozen=True)
class _Application:
    key: str
    fingerprint: str
    frame: pd.DataFrame
    receipt: AcquisitionManifest
    cells: tuple[tuple[str, str, str], ...]

    @property
    def receipt_digest(self) -> str:
        return _digest(_json_bytes(self.receipt.to_dict()))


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
    _utc(manifest.acquired_at_utc)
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
        key = row["series_key"], row["obs_date"].isoformat(), row["asof_utc"].isoformat()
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
    fingerprint = _digest(_json_bytes(evidence))
    return _Application(
        identity, fingerprint, frame.drop(columns=["ingested_utc"], errors="ignore"), manifest, tuple(keys),
    )


def _logical_release(
    raw: str | None, revision: str | None, effective: pd.Timestamp, original: pd.Timestamp | None,
) -> tuple[str, ...] | None:
    try:
        info = json.loads(raw or "")["fetch_result"]
        if (
            (info["availability_basis"], info["availability_precision"]) != ("release", "timestamp")
            or len(info["acquisitions"]) != 1
            or _utc(info["source_asof_utc"]) != effective
            or (original is not None and original != effective)
        ):
            return None
        manifest = info["acquisitions"][0]["manifest"]
        if (
            (manifest["source"], manifest["dataset"]) != (info["source"], info["dataset"])
            or not manifest["configured_source_id"]
            or not manifest["acquisition_id"]
            or not _is_digest(manifest["payload_sha256"])
        ):
            return None
        return info["source"], info["dataset"], info["original_series_key"], manifest["configured_source_id"], revision or ""
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None


def _check_projection(rows: pa.Table, incoming: pd.DataFrame) -> None:
    target = incoming["series_key"].iloc[0]
    existing = {}
    source_bindings = set()
    for row in rows.filter(pc.equal(rows["series_key"], target)).to_pylist():
        cell = pd.Timestamp(row["obs_date"], tz="UTC"), pd.Timestamp(row["asof_utc"], tz="UTC")
        release_time = row["release_time_utc"]
        original = None if release_time is None else pd.Timestamp(release_time, tz="UTC")
        identity = _logical_release(row["meta_json"], row["revision_id"], cell[1], original)
        existing[cell] = identity
        if identity is not None:
            source_bindings.add(identity[:4])
    for row in incoming.itertuples(index=False):
        revision = getattr(row, "revision_id", None)
        cell = row.obs_date, row.asof_utc
        # The application validator has already checked its raw release clock.
        identity = _logical_release(row.meta_json, None if pd.isna(revision) else str(revision), cell[1], None)
        assert identity is not None
        if (source_bindings and source_bindings != {identity[:4]}) or (
            cell in existing and existing[cell] != identity
        ):
            raise PITContractError("Cannot replace a distinct or unverified logical release at the durable key.")


def _accepted_application(
    conn: duckdb.DuckDBPyConnection,
    application: _Application,
    previous_version: str,
    history: Sequence[tuple[RecordedStoreVersion, dict[str, Any]]],
) -> RecordedStoreVersion | None:
    acquisition_id = application.receipt.acquisition_id
    if acquisition_id in history[0][1]["baseline_acquisition_ids"]:
        raise ReplayError("This acquisition is already represented by the adopted baseline")
    receipt_digest = application.receipt_digest
    applied_cells: set[tuple[str, ...]] = set()
    for version, manifest in history[1:]:
        accepted = manifest["application"]
        if accepted["acquisition_id"] != acquisition_id:
            continue
        if accepted["receipt_sha256"] != receipt_digest:
            raise ReplayError("Recorded acquisition evidence conflicts with the accepted receipt")
        if accepted["key"] == application.key:
            if accepted["fingerprint"] != application.fingerprint or manifest["previous_version"] != previous_version:
                raise ReplayError("Recorded application evidence conflicts with the accepted input")
            _read_version(conn, version.version_id).rows()
            return version
        applied_cells.update(tuple(cell) for cell in accepted["cells"])
    if applied_cells.intersection(application.cells):
        raise ReplayError("An overlapping slice of the same acquisition was already accepted")
    return None


class PITRecordedHistory:
    """One local DuckDB lineage of immutable bounded PIT commits."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path).resolve()
        self._visibility_session = uuid4().hex
        self._last_visibility: int | None = None
        self._pending_clock_fault: tuple[int, int | None] | None = None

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
            prior = conn.execute(f"SELECT {_VERSION_FIELDS} FROM {_TABLE} ORDER BY sequence LIMIT 1").fetchall()
            if prior:
                existing = _VersionRecord.read(prior[0])
                if existing.version.sequence != 0 or existing.manifest["baseline_pin"] != pin:
                    raise ReplayError("This recorded history already has a different baseline")
                existing.rows()
                return existing.version
            metadata = {
                "lineage_id": uuid4().hex, "sequence": 0, "previous_version": None,
                "baseline_pin": pin, "bounds": bounds._json(), "application": None,
                "baseline_acquisition_ids": _acquisition_ids(rows),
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
            history = _verified_history(conn)
            retry = _accepted_application(conn, application, previous_version, history)
            if retry is not None:
                return retry

            if history[-1][0].version_id != previous_version:
                raise ReplayError("Recorded PIT history advanced or the expected version is unavailable")
            head = _read_version(conn, previous_version)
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
                "bounds": scope._json(), "application": {
                    "key": application.key, "fingerprint": application.fingerprint,
                    "acquisition_id": application.receipt.acquisition_id,
                    "receipt_sha256": application.receipt_digest,
                    "cells": application.cells,
                },
            }
            return self._publish(conn, metadata, rows)

    def list_versions(
        self, *, start_sequence: int | None = None, end_sequence: int | None = None,
    ) -> tuple[RecordedStoreVersion, ...]:
        """List commit identities in ascending order within an inclusive sequence range."""
        start = 0 if start_sequence is None else start_sequence
        end = _MAX_SEQUENCE if end_sequence is None else end_sequence
        if not 0 <= start <= end <= _MAX_SEQUENCE:
            raise ReplayError("Recorded version sequence bounds are invalid")
        with self._connect() as conn:
            conn.begin()
            history = _verified_history(conn, through=end)
        return tuple(version for version, _ in history if version.sequence >= start)

    def observe_visibility(self) -> PITVisibilityObservation:
        """Record one head observation from a fresh local read transaction."""
        # Order the local clock probes with receipt publication across recorders.
        with _VISIBILITY_PROBE_LOCK:
            if self._pending_clock_fault is not None:
                self._record_clock_fault()
            started = time_ns()
            if self._last_visibility is not None and started < self._last_visibility:
                self._reject_visibility_clock(started, None)
            with self._connect() as reader:
                reader.begin()
                high_water = recorded_clock_high_water(reader)
                stepped = high_water is not None and started < high_water
                head = None if stepped else _verified_history(reader)[-1][0]
            if head is None:
                self._last_visibility = high_water
                self._reject_visibility_clock(started, None)
            finished = time_ns()
            if finished <= started:
                self._reject_visibility_clock(started, finished)
            # Remember the clock sample even if persisting the observation fails.
            self._last_visibility = finished
            with self._connect() as conn, _pit_write_transaction(conn):
                retained = _verified_history(conn, through=head.sequence)[-1][0]
                if retained != head:
                    raise ReplayError("The reader's observed version is no longer in the history")
                return publish_observation(conn, self._visibility_session, head, started, finished)

    def _reject_visibility_clock(self, started: int, finished: int | None) -> NoReturn:
        self._pending_clock_fault = started, finished
        self._record_clock_fault()
        raise ReplayError("The local UTC clock failed to advance monotonically during visibility capture")

    def _record_clock_fault(self) -> None:
        assert self._pending_clock_fault is not None
        started, finished = self._pending_clock_fault
        with self._connect() as conn, _pit_write_transaction(conn):
            publish_clock_fault(conn, self._visibility_session, started, finished, self._last_visibility)
        self._visibility_session = uuid4().hex
        self._last_visibility = None
        self._pending_clock_fault = None

    def resolve_visibility(self, cutoff: pd.Timestamp) -> PITVisibilityResolution | None:
        """Resolve a UTC cutoff proven by reader observations, or return unknown."""
        cutoff = _utc(cutoff)
        if self._pending_clock_fault is not None:
            raise ReplayError("A detected local clock fault must be recorded before resolving visibility")
        with self._connect() as conn:
            conn.begin()
            history = _verified_history(conn)
            return resolve_recorded_visibility(conn, {version.version_id: version for version, _ in history}, cutoff)

    def select_slices(self, version_id: str, requests: Sequence[PITSelectionRequest]) -> PITSelectionResult:
        """Resolve one exact recorded version and read it with verified provenance."""
        if not _is_digest(version_id):
            raise ReplayError("A recorded version must be selected by exact ID")
        resolved = PITAccessor._resolve_selection_requests(requests)
        with self._connect() as conn:
            conn.begin()
            state = _read_version(conn, version_id)
            _verified_history(conn, through=state.version.sequence)
        return _select_frozen_rows(state.rows(), state.bounds, resolved, recorded_version=state.version)

    @staticmethod
    def _publish(conn: duckdb.DuckDBPyConnection, metadata: dict[str, Any], rows: pa.Table) -> RecordedStoreVersion:
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, rows.schema) as writer:
            writer.write_table(rows)
        data = sink.getvalue().to_pybytes()
        document = _json_bytes({**metadata, "format_version": 1, "rows_sha256": _digest(data)})
        version_id = _digest(document)
        conn.execute(
            f"INSERT INTO {_TABLE} VALUES (?, ?, ?, ?)", [metadata["sequence"], version_id, document, data],
        )
        return RecordedStoreVersion(metadata["lineage_id"], version_id, metadata["sequence"])
