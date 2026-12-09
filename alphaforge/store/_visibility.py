"""Evidence from fresh local readers of an append-only PIT history."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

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
    manifest = _json_bytes({
        "policy": _POLICY,
        "reader_session": session,
        "version_id": version.version_id,
        "started_ns": started_ns,
        "finished_ns": finished_ns,
    })
    digest = hashlib.sha256(manifest).hexdigest()
    receipt = _read_observation(digest, manifest, {version.version_id: version})
    conn.execute(f"CREATE TABLE IF NOT EXISTS {_TABLE} (receipt_id VARCHAR PRIMARY KEY, manifest BLOB NOT NULL)")
    conn.execute(f"INSERT INTO {_TABLE} VALUES (?, ?)", [digest, manifest])
    return receipt


def _read_observation(
    receipt_id: str, document: bytes, versions: Mapping[str, RecordedStoreVersion],
) -> PITVisibilityObservation:
    if hashlib.sha256(document).hexdigest() != receipt_id:
        raise ReplayError("Recorded visibility receipt failed digest verification")
    try:
        fields = json.loads(document)
        session = fields["reader_session"]
        started, finished = fields["started_ns"], fields["finished_ns"]
        if (
            fields["policy"] != _POLICY
            or not isinstance(session, str) or not session
            or type(started) is not int or type(finished) is not int
            or not 0 < started < finished <= pd.Timestamp.max.value
        ):
            raise ValueError("invalid reader observation")
        version = versions[fields["version_id"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayError("Recorded visibility receipt is invalid or refers to an unavailable version") from exc
    return PITVisibilityObservation(
        receipt_id, session, version, pd.Timestamp(started, unit="ns", tz="UTC"),
        pd.Timestamp(finished, unit="ns", tz="UTC"),
    )


def read_observations(
    conn: duckdb.DuckDBPyConnection, versions: Mapping[str, RecordedStoreVersion],
) -> tuple[PITVisibilityObservation, ...]:
    try:
        rows = conn.execute(f"SELECT receipt_id, manifest FROM {_TABLE}").fetchall()
    except duckdb.CatalogException:
        return ()
    observations = sorted(
        (_read_observation(digest, manifest, versions) for digest, manifest in rows),
        key=lambda item: (item.started_at, item.receipt_id),
    )
    prior_in_session: dict[str, PITVisibilityObservation] = {}
    for observation in observations:
        previous = prior_in_session.get(observation.reader_session)
        if previous is not None and (
            previous.finished_at > observation.started_at or previous.version.sequence > observation.version.sequence
        ):
            raise ReplayError("Recorded visibility receipts are inconsistent within a reader session")
        prior_in_session[observation.reader_session] = observation
    return tuple(observations)


def resolve_observations(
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
