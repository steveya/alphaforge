"""Local, content-addressed replay for bounded, committed PIT inputs."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, Sequence
from uuid import uuid4

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..features.realization import FitState
from ..pit._selection import (
    PITSelectionRequest,
    PITSelectionResult,
    RecordedStoreVersion,
    ResolvedSelection,
)
from ..pit._selection_sql import committed_pit_reader, duckdb_timestamp, read_selection_batch
from ..pit.accessor import _PIT_TABLE, PITAccessor


class ReplayError(ValueError):
    """A replay pin cannot be resolved or verified."""


def _utc(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ReplayError("Replay bounds and cutoffs require timezone-aware timestamps")
    timestamp = timestamp.tz_convert("UTC")
    if not 1 <= timestamp.year <= 9999:
        raise ReplayError("Replay timestamps must be in UTC years 1 through 9999.")
    return timestamp


@dataclass(frozen=True)
class PITReplayBounds:
    """The series, inclusive observation interval, and latest effective release."""

    series_keys: tuple[str, ...]
    start: pd.Timestamp
    end: pd.Timestamp
    through: pd.Timestamp

    def __post_init__(self) -> None:
        keys = self.series_keys
        if not keys or isinstance(keys, str) or any(not isinstance(key, str) or not key.strip() for key in keys):
            raise ReplayError("Replay requires explicit, nonempty series keys")
        object.__setattr__(self, "series_keys", tuple(sorted(set(keys))))
        for name in ("start", "end", "through"):
            object.__setattr__(self, name, _utc(getattr(self, name)))
        if self.start > self.end:
            raise ReplayError("Replay observation bounds are reversed")

    def _contains(self, other: PITReplayBounds) -> bool:
        return (
            set(other.series_keys).issubset(self.series_keys)
            and self.start <= other.start <= other.end <= self.end
            and other.through <= self.through
        )

    def _sql_parameters(self) -> list[Any]:
        # DuckDB stores PIT instants at microsecond precision.
        return [
            list(self.series_keys), duckdb_timestamp(self.start.tz_localize(None), round_up=True),
            duckdb_timestamp(self.end.tz_localize(None)), duckdb_timestamp(self.through.tz_localize(None)),
        ]

    def _json(self) -> dict[str, Any]:
        return {
            "series_keys": list(self.series_keys), "start": self.start.isoformat(),
            "end": self.end.isoformat(), "through": self.through.isoformat(),
        }


@dataclass(frozen=True)
class ReplaySpec:
    """Recorded build cutoffs, training scope, calendar policy, and JSON parameters."""

    cutoffs: tuple[pd.Timestamp, ...]
    fit: PITReplayBounds
    calendar_policy: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        cutoffs = tuple(map(_utc, self.cutoffs))
        if not cutoffs or tuple(sorted(set(cutoffs))) != cutoffs:
            raise ReplayError("Replay requires strictly increasing decision cutoffs")
        object.__setattr__(self, "cutoffs", cutoffs)
        if self.fit.end > self.fit.through or self.fit.through > cutoffs[0]:
            raise ReplayError("The training window must close by the first decision cutoff")
        if not isinstance(self.calendar_policy, str) or not self.calendar_policy.strip():
            raise ReplayError("Replay requires an explicit calendar policy")

    def _json(self) -> dict[str, Any]:
        return {
            "cutoffs": [cutoff.isoformat() for cutoff in self.cutoffs], "fit": self.fit._json(),
            "calendar_policy": self.calendar_policy, "parameters": self.parameters,
        }

    @classmethod
    def _from_json(cls, spec: dict[str, Any]) -> ReplaySpec:
        return cls(
            cutoffs=tuple(map(_utc, spec["cutoffs"])), fit=PITReplayBounds(**spec["fit"]),
            calendar_policy=spec["calendar_policy"], parameters=spec["parameters"],
        )


class ReplayRecipe(Protocol):
    """A versioned builder that reads inputs from the supplied local PIT accessor."""

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    def fit(self, pit: PITAccessor, spec: ReplaySpec) -> FitState: ...

    def build(self, pit: PITAccessor, spec: ReplaySpec, state: FitState) -> pd.DataFrame: ...


_PIT_SCHEMA = pa.schema([
    ("series_key", pa.string()), ("obs_date", pa.timestamp("us")), ("asof_utc", pa.timestamp("us")),
    ("value", pa.float64()), ("release_time_utc", pa.timestamp("us")),
    ("revision_id", pa.string()), ("source", pa.string()), ("meta_json", pa.string()),
    ("ingested_utc", pa.timestamp("us")),
])
_PIT_COLUMNS = ", ".join(_PIT_SCHEMA.names)
_PIT_BOUNDS = "series_key IN (SELECT unnest(?)) AND obs_date BETWEEN ? AND ? AND asof_utc <= ?"


def _json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise ReplayError("Replay metadata and fitted state must be JSON serializable") from exc


def _output_table(frame: pd.DataFrame) -> pa.Table:
    if not len(frame.columns):
        raise ReplayError("Canonical replay output requires at least one column")
    if (
        not isinstance(frame.index, pd.RangeIndex) or frame.index.name is not None
        or not frame.index.equals(pd.RangeIndex(len(frame)))
        or not frame.columns.is_unique or not all(isinstance(name, str) for name in frame.columns)
    ):
        raise ReplayError("Canonical replay output requires explicit named columns and a default index")
    return pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(None)


def _recipe_id(recipe: ReplayRecipe) -> dict[str, str]:
    identity = {"name": recipe.name, "version": recipe.version}
    if any(not isinstance(value, str) or not value.strip() for value in identity.values()):
        raise ReplayError("Replay requires a recipe name and version")
    return identity


def _acquisition_ids(rows: pa.Table) -> list[str]:
    ids = set()
    for raw in set(rows["meta_json"].to_pylist()) - {None}:
        try:
            for item in json.loads(raw)["fetch_result"]["acquisitions"]:
                acquisition_id = (item["manifest"] or {}).get("acquisition_id")
                if isinstance(acquisition_id, str) and acquisition_id:
                    ids.add(acquisition_id)
        except (ValueError, KeyError, TypeError, AttributeError):
            # Legacy rows can lack canonical acquisition lineage.
            continue
    return sorted(ids)


@contextmanager
def _fresh_pit(rows: pa.Table, *, bounds: PITReplayBounds | None = None) -> Iterator[PITAccessor]:
    if not rows.schema.equals(_PIT_SCHEMA, check_metadata=False):
        raise ReplayError("Unsupported recorded PIT row schema")
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        conn.register("replay_rows", rows)
        predicate = f" WHERE {_PIT_BOUNDS}" if bounds is not None else ""
        conn.execute(
            f"INSERT INTO {_PIT_TABLE} ({_PIT_COLUMNS}) SELECT {_PIT_COLUMNS} FROM replay_rows{predicate}",
            bounds._sql_parameters() if bounds is not None else [],
        )
        conn.unregister("replay_rows")
        yield pit


def _capture_rows(pit: PITAccessor, bounds: PITReplayBounds) -> pa.Table:
    with committed_pit_reader(pit.conn) as reader:
        return reader.sql(
            f"SELECT {_PIT_COLUMNS} FROM {_PIT_TABLE} WHERE {_PIT_BOUNDS}"
            " ORDER BY series_key, obs_date, asof_utc",
            params=bounds._sql_parameters(),
        ).arrow().read_all().cast(_PIT_SCHEMA)


def _select_frozen_rows(
    rows: pa.Table,
    bounds: PITReplayBounds,
    resolved: Sequence[ResolvedSelection],
    *,
    pin: str | None = None,
    recorded_version: RecordedStoreVersion | None = None,
) -> PITSelectionResult:
    for item in resolved:
        request = item.request
        requested = PITReplayBounds(
            (request.series.series_key,), item.bounds.start, item.bounds.end, request.cutoff.at,
        )
        if not bounds._contains(requested):
            scope = "pin coverage" if pin is not None else "recorded version scope"
            raise ReplayError(f"PIT selection request {request.request_id!r} exceeds {scope}")
    with _fresh_pit(rows) as pit:
        return read_selection_batch(pit.conn, resolved, pin=pin, recorded_version=recorded_version)


def _build_output(
    rows: pa.Table, bounds: PITReplayBounds, spec: ReplaySpec, recipe: ReplayRecipe, state: FitState,
) -> tuple[pd.DataFrame, pa.Table]:
    with _fresh_pit(rows, bounds=replace(bounds, through=spec.cutoffs[-1])) as evaluation:
        output = recipe.build(evaluation, spec, state)
    return output, _output_table(output)


class DatasetReplayStore:
    """Publish and resolve verified pins in a local directory of immutable blobs."""

    def __init__(self, root: str | Path) -> None:
        self._objects = Path(root).resolve() / "objects"
        self._objects.mkdir(parents=True, exist_ok=True)

    def _read(self, pin: str) -> bytes:
        if not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin):
            raise ReplayError("A replay pin must be a SHA-256 digest")
        try:
            payload = (self._objects / pin).read_bytes()
        except OSError as exc:
            raise ReplayError(f"Replay object {pin} is unavailable") from exc
        if hashlib.sha256(payload).hexdigest() != pin:
            raise ReplayError(f"Replay object {pin} failed digest verification")
        return payload

    def _publish(self, payload: bytes) -> str:
        pin = hashlib.sha256(payload).hexdigest()
        destination = self._objects / pin
        if destination.exists():
            self._read(pin)
            return pin
        with tempfile.NamedTemporaryFile(dir=self._objects) as staged:
            staged.write(payload)
            staged.flush()
            os.fsync(staged.fileno())
            try:
                os.link(staged.name, destination)
            except FileExistsError:
                self._read(pin)
        return pin

    def _publish_rows(self, table: pa.Table) -> str:
        buffer = pa.BufferOutputStream()
        pq.write_table(table, buffer)
        return self._publish(buffer.getvalue().to_pybytes())

    def _read_rows(self, pin: str) -> pa.Table:
        payload = self._read(pin)
        try:
            return pq.read_table(io.BytesIO(payload))
        except (OSError, ValueError) as exc:
            raise ReplayError(f"Replay object {pin} is not a readable Parquet table") from exc

    def _publish_output(self, table: pa.Table) -> str:
        buffer = pa.BufferOutputStream()
        with pa.ipc.new_stream(buffer, table.schema) as writer:
            writer.write_table(table)
        return self._publish(buffer.getvalue().to_pybytes())

    def _read_output(self, pin: str) -> pa.Table:
        payload = self._read(pin)
        try:
            with pa.ipc.open_stream(payload) as reader:
                return reader.read_all()
        except (OSError, ValueError) as exc:
            raise ReplayError(f"Replay object {pin} is not a readable Arrow table") from exc

    def read_manifest(self, pin: str) -> dict[str, Any]:
        """Read verified JSON for a dataset, PIT version, or fit-state pin."""
        try:
            manifest = json.loads(self._read(pin))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ReplayError(f"Replay object {pin} is not a JSON manifest") from exc
        if not isinstance(manifest, dict) or manifest.get("manifest_version") != 1:
            raise ReplayError(f"Unsupported replay manifest at {pin}")
        return manifest

    def _manifest(self, pin: str, kind: str) -> dict[str, Any]:
        manifest = self.read_manifest(pin)
        if manifest.get("kind") != kind:
            raise ReplayError(f"Replay object {pin} is not a {kind} manifest")
        return manifest

    def capture_pit(self, pit: PITAccessor, bounds: PITReplayBounds) -> str:
        """Freeze one committed, bounded row state with its original PIT lineage."""
        rows = _capture_rows(pit, bounds)
        return self._publish(_json_bytes({
            "kind": "pit", "manifest_version": 1, "capture_id": uuid4().hex,
            "bounds": bounds._json(), "row_count": len(rows), "rows": self._publish_rows(rows),
            "acquisition_ids": _acquisition_ids(rows),
        }))

    def _read_pit(self, pin: str) -> tuple[PITReplayBounds, pa.Table]:
        manifest = self._manifest(pin, "pit")
        rows = self._read_rows(manifest["rows"])
        if len(rows) != manifest["row_count"]:
            raise ReplayError("Recorded PIT row count differs from the manifest")
        return PITReplayBounds(**manifest["bounds"]), rows

    @contextmanager
    def open_pit(self, pin: str) -> Iterator[PITAccessor]:
        """Open a verified PIT version in a fresh disposable DuckDB store."""
        _, rows = self._read_pit(pin)
        with _fresh_pit(rows) as pit:
            yield pit

    def select_slices(self, pin: str, requests: Sequence[PITSelectionRequest]) -> PITSelectionResult:
        """Select within one verified frozen PIT scope and return its identity."""
        resolved = PITAccessor._resolve_selection_requests(requests)
        bounds, rows = self._read_pit(pin)
        return _select_frozen_rows(rows, bounds, resolved, pin=pin)

    @staticmethod
    def _check_scope(bounds: PITReplayBounds, spec: ReplaySpec) -> None:
        if not bounds._contains(spec.fit) or spec.cutoffs[-1] > bounds.through:
            raise ReplayError("Training scope or decision cutoffs exceed recorded PIT coverage")

    def record_dataset(
        self, pit_version: str, spec: ReplaySpec, recipe: ReplayRecipe,
    ) -> tuple[str, pd.DataFrame]:
        """Fit within the pinned training slice, build, and publish the dataset manifest."""
        bounds, rows = self._read_pit(pit_version)
        identity = _recipe_id(recipe)
        scope = json.loads(_json_bytes({
            "pit_version": pit_version, "spec": spec._json(), "recipe": identity,
        }))
        self._check_scope(bounds, spec)
        with _fresh_pit(rows, bounds=spec.fit) as training:
            state = recipe.fit(training, ReplaySpec._from_json(scope["spec"]))
        if (
            type(state) is not FitState or not isinstance(state.meta, dict)
            or not isinstance(state.state_id, str) or not state.state_id.strip()
        ):
            raise ReplayError("The replay recipe must return a JSON-backed FitState")
        state_payload = _json_bytes({
            "kind": "fit_state", "manifest_version": 1, **scope,
            "state": {"state_id": state.state_id, "meta": state.meta},
        })
        # Build with the serialized form that replay will use.
        fitted = FitState(**json.loads(state_payload)["state"])
        output, table = _build_output(rows, bounds, ReplaySpec._from_json(scope["spec"]), recipe, fitted)
        pin = self._publish(_json_bytes({
            "kind": "dataset", "manifest_version": 1, **scope,
            "fit_state": self._publish(state_payload), "output": self._publish_output(table),
            "output_schema": [(field.name, str(field.type)) for field in table.schema],
        }))
        return pin, output

    def replay_dataset(self, pin: str, recipe: ReplayRecipe) -> pd.DataFrame:
        """Rebuild offline from the exact pinned rows and fitted state, then compare."""
        manifest = self._manifest(pin, "dataset")
        if manifest["recipe"] != _recipe_id(recipe):
            raise ReplayError("Replay recipe name or version differs from the dataset manifest")
        spec = ReplaySpec._from_json(manifest["spec"])
        bounds, rows = self._read_pit(manifest["pit_version"])
        self._check_scope(bounds, spec)
        state = self._manifest(manifest["fit_state"], "fit_state")
        if any(state[key] != manifest[key] for key in ("pit_version", "recipe", "spec")):
            raise ReplayError("Fitted state scope differs from the dataset manifest")
        expected = self._read_output(manifest["output"])
        output, table = _build_output(rows, bounds, spec, recipe, FitState(**state["state"]))
        if not table.equals(expected):
            raise ReplayError("Rebuilt dataset differs from the pinned canonical output")
        return output
