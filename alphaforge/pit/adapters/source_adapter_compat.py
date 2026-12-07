"""Compatibility bridge: SourceAdapter → PITAdapter.

Wraps a unified ``SourceAdapter`` so it can be used anywhere the legacy
``PITAdapter`` interface is expected (e.g., in nowcast-data's PITDataManager).

This enables a gradual migration: callers keep using ``PITAdapter.fetch_asof()``,
while the underlying fetch goes through the unified data layer.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Any

import pandas as pd

from alphaforge.pit.adapters.base import PITAdapter
from alphaforge.pit.exceptions import PITContractError, PITNotSupportedError
from alphaforge.pit.observation import PITObservation, SeriesMetadata

if TYPE_CHECKING:
    from alphaforge.data.adapter import SourceAdapter
    from alphaforge.data.contracts import DatasetContract


class SourceAdapterPITCompat(PITAdapter):
    """Bridge a ``SourceAdapter`` into the ``PITAdapter`` interface.

    Parameters
    ----------
    adapter : SourceAdapter
        The unified source adapter to wrap.
    dataset : str
        The dataset key to use in ``Query.table`` (e.g. ``"macro.fred"``).
    frequency : str
        Default frequency label for generated ``PITObservation`` records.

    Only explicitly declared date-precision snapshots or release revisions can
    use this bridge. Timestamp releases require the unified API to retain their
    exact availability. Date labels remain date labels, not release instants.
    """

    def __init__(
        self,
        adapter: SourceAdapter,
        dataset: str,
        frequency: str = "Q",
    ) -> None:
        self._adapter = adapter
        self._dataset = dataset
        self._frequency = frequency

    @property
    def name(self) -> str:
        return f"{self._adapter.source_name}_compat"

    def supports_pit(self, series_id: str) -> bool:
        """Whether the dataset guarantees can be represented by this date API."""
        return self._date_contract() is not None

    def _date_contract(self) -> DatasetContract | None:
        describe = getattr(self._adapter, "describe", None)
        if describe is None:
            return None
        try:
            contract = describe(self._dataset)
        except (NotImplementedError, KeyError):
            return None
        return contract if self._supports_contract(contract) else None

    @staticmethod
    def _supports_contract(contract: DatasetContract) -> bool:
        return (
            contract.supports_asof
            and contract.availability_precision == "date"
            and "value" in contract.columns
            and (
                (contract.result_kind == "snapshot" and contract.availability_basis == "snapshot")
                or (contract.result_kind == "revisions" and contract.availability_basis == "release")
            )
        )

    def list_vintages(self, series_id: str) -> list[date]:
        """SourceAdapter has no vintage-discovery operation."""
        raise NotImplementedError("SourceAdapter does not support vintage listing.")

    def fetch_asof(
        self,
        series_id: str,
        asof_date: date,
        start: date | None = None,
        end: date | None = None,
        *,
        metadata: SeriesMetadata | None = None,
        **kwargs: Any,
    ) -> list[PITObservation]:
        """Fetch one date snapshot after validating the source's guarantees."""
        from alphaforge.data.query import Query

        contract = self._date_contract()
        if contract is None:
            raise PITNotSupportedError(
                series_id,
                "The legacy bridge requires declared date-precision PIT semantics; "
                "use the unified API for timestamp precision or observations.",
            )
        for label, value in (("asof_date", asof_date), ("start", start), ("end", end)):
            if value is not None:
                timestamp = pd.to_datetime(value, utc=True)
                if pd.isna(timestamp) or timestamp != timestamp.normalize():
                    raise PITContractError(f"{label} must be a date; intraday cutoffs require the unified API.")

        source_series_id = metadata.source_series_id if metadata else series_id
        query = Query(
            table=self._dataset,
            columns=["value", "meta_json"] if "meta_json" in contract.columns else ["value"],
            start=pd.Timestamp(start) if start else None,
            end=pd.Timestamp(end) if end else None,
            entities=[source_series_id],
            asof=pd.Timestamp(asof_date),
        )
        assert query.asof is not None

        contract.validate_query(query)
        result = self._adapter.fetch(query, **kwargs)
        if not result.complete:
            raise PITContractError("A partial acquisition cannot represent a complete legacy PIT snapshot.")
        try:
            contract.validate_result(query, result)
            # In particular, selected snapshots cannot be reused for a different
            # cutoff; revisions can select their latest whole row at the cutoff.
            result.as_timeseries(asof=query.asof, entity=source_series_id)
        except (ValueError, TypeError) as exc:
            raise PITContractError(str(exc)) from exc

        frame = result.data.copy()
        for column in ("obs_date", "asof_utc"):
            try:
                timestamps = pd.to_datetime(frame[column], utc=True, format="mixed")
            except (TypeError, ValueError) as exc:
                raise PITContractError(f"Invalid {column} date labels.") from exc
            if timestamps.isna().any() or (timestamps != timestamps.dt.normalize()).any():
                raise PITContractError(f"{column} contains intraday or missing dates that the legacy API cannot preserve.")
            frame[column] = timestamps
        if result.data.empty:
            return []
        frame = frame.sort_values("asof_utc", kind="stable").drop_duplicates("obs_date", keep="last")
        frame = frame.sort_values("obs_date")
        try:
            values = pd.to_numeric(frame["value"], errors="raise")
        except (TypeError, ValueError) as exc:
            raise PITContractError("Legacy PIT values must be numeric.") from exc
        if not values.map(lambda value: pd.notna(value) and math.isfinite(value)).all():
            raise PITContractError("Legacy PIT values must be finite and non-null.")
        frame["value"] = values

        observations: list[PITObservation] = []
        for _, row in frame.iterrows():
            observations.append(
                PITObservation(
                    series_key=metadata.series_key if metadata else series_id,
                    source=result.source,
                    source_series_id=source_series_id,
                    asof_date=query.asof.date(),
                    vintage_date=row["asof_utc"].date(),
                    obs_date=row["obs_date"].date(),
                    value=float(row["value"]),
                    frequency=metadata.frequency if metadata else self._frequency,
                    units=metadata.units if metadata else None,
                    seasonal_adjustment=metadata.seasonal_adjustment if metadata else None,
                    ingested_at=datetime.now(timezone.utc),
                    provenance={
                        "dataset": result.dataset,
                        "adapter_name": result.adapter_name,
                        "result_kind": result.result_kind,
                        "availability_basis": result.availability_basis,
                        "availability_precision": result.availability_precision,
                        "snapshot_asof": result.snapshot_asof,
                        "cached_at": result.cached_at,
                        "acquisitions": [asdict(item) for item in result.acquisitions],
                        "source_meta_json": row.get("meta_json"),
                    },
                )
            )
        return observations
