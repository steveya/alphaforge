"""Bounded as-of views of versioned return observations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from pandas.api.types import is_number


@dataclass(frozen=True)
class ReturnPanel:
    """Validated decimal returns and their observed or declared availability.

    A release snapshot identifies the source of the rows. The availability basis
    distinguishes observed source availability from an assumed research clock.
    Observations may have multiple vintages with different availability dates.
    """

    _rows: pd.DataFrame
    snapshot: str
    availability_basis: str

    @classmethod
    def from_records(
        cls,
        rows: pd.DataFrame,
        *,
        snapshot: str,
        availability_basis: str,
    ) -> ReturnPanel:
        keys = ["observation", "series", "available_at"]
        if not snapshot or availability_basis not in {"observed", "research_convention"}:
            raise ValueError("A snapshot and a recognized availability basis are required")
        if not rows.columns.is_unique or set(rows.columns) != {*keys, "return"}:
            raise ValueError("Return observations do not match the required schema")
        normalized = rows.loc[:, [*keys, "return"]].copy()
        for key in ("observation", "available_at"):
            if normalized[key].map(is_number).any():
                raise ValueError("Return clocks must use explicit dates or timestamps")
            normalized[key] = pd.to_datetime(
                normalized[key], format="mixed", utc=True, errors="raise"
            )
        if normalized[keys].isna().any().any() or normalized.duplicated(keys).any():
            raise ValueError("Return observations require known, unique keys and availability")
        if not normalized["series"].map(lambda value: isinstance(value, str) and bool(value)).all():
            raise ValueError("Return series require nonempty text identifiers")
        if (normalized["available_at"] < normalized["observation"]).any():
            raise ValueError("Availability cannot precede the observation")
        returns = normalized["return"]
        invalid_types = (
            bool,
            np.bool_,
            date,
            timedelta,
            np.datetime64,
            np.timedelta64,
            complex,
            np.complexfloating,
        )
        if returns.map(lambda value: isinstance(value, invalid_types)).any():
            raise ValueError("Returns must be real decimal values or missing")
        numeric = pd.to_numeric(returns, errors="raise")
        if np.iscomplexobj(numeric.to_numpy()):
            raise ValueError("Returns must be real decimal values or missing")
        normalized["return"] = numeric.astype(float)
        if np.isinf(normalized["return"].to_numpy()).any():
            raise ValueError("Infinite returns are invalid")
        return cls(
            normalized.sort_values(keys, kind="stable").reset_index(drop=True),
            snapshot,
            availability_basis,
        )

    def as_of(self, cutoff: object) -> pd.DataFrame:
        """Select the latest eligible vintage, retaining reported missing values."""
        if not isinstance(cutoff, (str, date, np.datetime64)):
            raise ValueError("A scalar, known cutoff must use an explicit date or timestamp")
        end = pd.to_datetime(cutoff, utc=True, errors="raise")
        if not isinstance(end, pd.Timestamp) or pd.isna(end):
            raise ValueError("A scalar, known cutoff is required")
        eligible = self._rows[self._rows["available_at"] <= end]
        return eligible.drop_duplicates(["observation", "series"], keep="last").reset_index(
            drop=True
        )
