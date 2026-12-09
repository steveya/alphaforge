"""Evidence from fresh local readers of an append-only PIT history."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import duckdb
import pandas as pd

from ..pit._selection import RecordedStoreVersion
from .replay import ReplayError, _json_bytes

_TABLE = "pit_visibility_observations"
_POLICY = "local-system-utc-reader-bracket-v1"


@dataclass(frozen=True)
class PITVisibilityObservation:
    """A fresh reader saw the version at some instant between these UTC bounds."""

    receipt_id: str
    reader_session: str
    version: RecordedStoreVersion
    started_at: pd.Timestamp
    finished_at: pd.Timestamp


@dataclass(frozen=True)
class PITVisibilityResolution:
    """Two same-session observations show the head at the requested UTC cutoff."""

    cutoff: pd.Timestamp
    before: PITVisibilityObservation
    after: PITVisibilityObservation

    @property
    def version(self) -> RecordedStoreVersion:
        return self.before.version


def publish_observation(
    conn: duckdb.DuckDBPyConnection,
    session: str,
    version: RecordedStoreVersion,
    started_ns: int,
    finished_ns: int,
) -> PITVisibilityObservation:
    receipt_id = _publish_receipt(conn, {
        "kind": "head",
        "reader_session": session,
        "version_id": version.version_id,
        "started_ns": started_ns,
        "finished_ns": finished_ns,
    })
    return _observation(receipt_id, session, version, started_ns, finished_ns)


def publish_clock_fault(
    conn: duckdb.DuckDBPyConnection, session: str, started_ns: int, finished_ns: int | None, previous_ns: int | None,
) -> None:
    receipts = _read_receipts(conn)
    if any(fields["kind"] == "clock_fault" and fields["reader_session"] == session for _, fields in receipts):
        return
    high_water = _clock_high_water(receipts)
    _publish_receipt(conn, {
        "kind": "clock_fault",
        "reader_session": session,
        "started_ns": started_ns,
        "finished_ns": finished_ns,
        "previous_finished_ns": previous_ns,
        "recorded_high_water_ns": high_water,
    })


def _publish_receipt(conn: duckdb.DuckDBPyConnection, fields: dict[str, Any]) -> str:
    manifest = _json_bytes({"policy": _POLICY, **fields})
    digest = hashlib.sha256(manifest).hexdigest()
    _read_receipt(digest, manifest)
    conn.execute(f"CREATE TABLE IF NOT EXISTS {_TABLE} (receipt_id VARCHAR PRIMARY KEY, manifest BLOB NOT NULL)")
    conn.execute(f"INSERT INTO {_TABLE} VALUES (?, ?) ON CONFLICT DO NOTHING", [digest, manifest])
    return digest


def _read_receipt(receipt_id: str, document: bytes) -> dict[str, Any]:
    if hashlib.sha256(document).hexdigest() != receipt_id:
        raise ReplayError("Recorded visibility receipt failed digest verification")
    try:
        fields = json.loads(document)
        session = fields["reader_session"]
        started, finished = fields["started_ns"], fields["finished_ns"]
        if (
            fields["policy"] != _POLICY
            or not isinstance(session, str) or not session
            or not _is_wall_timestamp(started)
            or (finished is not None and not _is_wall_timestamp(finished))
        ):
            raise ValueError("invalid reader receipt")
        if fields["kind"] == "clock_fault":
            previous = fields["previous_finished_ns"]
            high_water = fields["recorded_high_water_ns"]
            if any(sample is not None and not _is_wall_timestamp(sample) for sample in (previous, high_water)):
                raise ValueError("invalid prior clock sample")
            stepped_between = previous is not None and started < previous
            stepped_during = finished is not None and finished <= started
            if not (stepped_between or stepped_during):
                raise ValueError("receipt lacks a clock fault")
        elif (
            fields["kind"] != "head" or finished is None or not started < finished
            or not isinstance(fields["version_id"], str)
        ):
            raise ValueError("invalid head observation")
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayError("Recorded visibility receipt is invalid") from exc
    return fields


def _is_wall_timestamp(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 < value <= pd.Timestamp.max.value


def _observation(
    receipt_id: str, session: str, version: RecordedStoreVersion, started: int, finished: int,
) -> PITVisibilityObservation:
    return PITVisibilityObservation(
        receipt_id, session, version, pd.Timestamp(started, unit="ns", tz="UTC"),
        pd.Timestamp(finished, unit="ns", tz="UTC"),
    )


def _read_receipts(conn: duckdb.DuckDBPyConnection) -> tuple[tuple[str, dict[str, Any]], ...]:
    # Looking up a missing table by name aborts a transaction on DuckDB 2.
    [(exists,)] = conn.execute(
        "SELECT EXISTS (SELECT 1 FROM duckdb_tables() "
        "WHERE database_name = current_database() AND schema_name = current_schema() AND table_name = ?)",
        [_TABLE],
    ).fetchall()
    if not exists:
        return ()
    rows = conn.execute(f"SELECT receipt_id, manifest FROM {_TABLE}").fetchall()
    return tuple((receipt_id, _read_receipt(receipt_id, manifest)) for receipt_id, manifest in rows)


def recorded_clock_high_water(conn: duckdb.DuckDBPyConnection) -> int | None:
    return _clock_high_water(_read_receipts(conn))


def _clock_high_water(receipts: Sequence[tuple[str, dict[str, Any]]]) -> int | None:
    clock_fields = ("started_ns", "finished_ns", "previous_finished_ns", "recorded_high_water_ns")
    return max(
        (sample for _, fields in receipts for key in clock_fields if (sample := fields.get(key)) is not None),
        default=None,
    )


def resolve_recorded_visibility(
    conn: duckdb.DuckDBPyConnection, versions: Mapping[str, RecordedStoreVersion], cutoff: pd.Timestamp,
) -> PITVisibilityResolution | None:
    invalidated = set()
    observations = []
    clock_gap = False
    for receipt_id, fields in _read_receipts(conn):
        session = fields["reader_session"]
        if fields["kind"] == "clock_fault":
            invalidated.add(session)
            readings = [fields["started_ns"], fields["finished_ns"], fields["previous_finished_ns"]]
            captured = [value for value in readings if value is not None]
            low = pd.Timestamp(min(captured), unit="ns", tz="UTC")
            high = pd.Timestamp(max(max(captured), fields["recorded_high_water_ns"] or 0), unit="ns", tz="UTC")
            clock_gap |= low <= cutoff <= high
            continue
        version = versions.get(fields["version_id"])
        if version is None:
            raise ReplayError("Recorded visibility receipt refers to an unavailable version")
        observations.append(_observation(receipt_id, session, version, fields["started_ns"], fields["finished_ns"]))
    if clock_gap:
        return None
    valid = sorted(
        (item for item in observations if item.reader_session not in invalidated),
        key=lambda item: (item.started_at, item.receipt_id),
    )
    prior_in_session: dict[str, PITVisibilityObservation] = {}
    for observation in valid:
        previous = prior_in_session.get(observation.reader_session)
        if previous is not None and (
            previous.finished_at > observation.started_at or previous.version.sequence > observation.version.sequence
        ):
            raise ReplayError("Recorded visibility receipts are inconsistent within a reader session")
        prior_in_session[observation.reader_session] = observation
    return _resolve_observations(cutoff, valid)


def _resolve_observations(
    cutoff: pd.Timestamp, observations: Sequence[PITVisibilityObservation],
) -> PITVisibilityResolution | None:
    before = [item for item in observations if item.finished_at <= cutoff]
    after = [item for item in observations if cutoff <= item.started_at]
    if not before or not after:
        return None
    lower = max(item.version.sequence for item in before)
    upper = min(item.version.sequence for item in after)
    if lower != upper:
        return None

    # The published observations arrive in start order. In each recorder
    # session, observation intervals are ordered and do not overlap.
    right: dict[str, PITVisibilityObservation] = {}
    for item in after:
        if item.version.sequence == upper:
            right.setdefault(item.reader_session, item)
    for item in reversed(before):
        if item.version.sequence == lower and item.reader_session in right:
            return PITVisibilityResolution(cutoff, item, right[item.reader_session])
    return None
