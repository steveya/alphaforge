"""FRED/ALFRED adapter for US macroeconomic data."""

from __future__ import annotations

import math
import os
import time
from datetime import date, datetime, timezone
from typing import Any

import requests

from alphaforge.pit.adapters.base import PITAdapter
from alphaforge.pit.exceptions import PITNotSupportedError, SourceFetchError, VintageNotFoundError
from alphaforge.pit.observation import PITObservation, SeriesMetadata
from alphaforge.pit.vintage import select_vintage_for_asof


class FREDALFREDAdapter(PITAdapter):
    """Adapter for FRED/ALFRED (Federal Reserve Economic Data).

    Uses the FRED API to retrieve point-in-time data using realtime_start/realtime_end.
    """

    BASE_URL = "https://api.stlouisfed.org/fred"

    def __init__(self, api_key: str | None = None) -> None:
        """Initialize FRED adapter.

        Args:
            api_key: FRED API key. If None, reads from FRED_API_KEY env var.
        """
        resolved_api_key = api_key or os.getenv("FRED_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "FRED API key required. Set FRED_API_KEY environment variable "
                "or pass api_key parameter."
            )
        self._api_key = resolved_api_key
        self._session = requests.Session()
        self._vintage_cache: dict[str, tuple[list[date], float]] = {}
        self._cache_ttl = 86400  # 24 hours

    @property
    def name(self) -> str:
        return "FRED_ALFRED"

    def supports_pit(self, series_id: str) -> bool:
        try:
            vintages = self.list_vintages(series_id)
            return len(vintages) > 0
        except Exception:
            return False

    def list_vintages(self, series_id: str) -> list[date]:
        cache_key = series_id
        if cache_key in self._vintage_cache:
            cached_data, cached_time = self._vintage_cache[cache_key]
            if time.time() - cached_time < self._cache_ttl:
                return cached_data.copy()

        url = f"{self.BASE_URL}/series/vintagedates"
        params = {
            "series_id": series_id,
            "api_key": self._api_key,
            "file_type": "json",
        }

        try:
            vintages = sorted({date.fromisoformat(value) for value in
                               self._request_rows(url, params, "vintage_dates")})
            self._vintage_cache[cache_key] = (vintages, time.time())
            return vintages.copy()
        except Exception as e:
            raise SourceFetchError("FRED_ALFRED", original_error=e) from e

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
        vintages = self.list_vintages(series_id)
        if not vintages:
            raise PITNotSupportedError(series_id, "No vintages available (non-revised series)")

        selected_vintage = select_vintage_for_asof(vintages, asof_date)
        if selected_vintage is None:
            raise VintageNotFoundError(series_id, asof_date)

        url = f"{self.BASE_URL}/series/observations"
        params: dict[str, str] = {
            "series_id": series_id,
            "api_key": self._api_key,
            "file_type": "json",
            "realtime_start": asof_date.strftime("%Y-%m-%d"),
            "realtime_end": asof_date.strftime("%Y-%m-%d"),
        }
        if start:
            params["observation_start"] = start.strftime("%Y-%m-%d")
        if end:
            params["observation_end"] = end.strftime("%Y-%m-%d")

        try:
            observations: list[PITObservation] = []
            ingested_at = datetime.now(timezone.utc)
            for obs_dict in self._request_rows(url, params, "observations"):
                value_str = obs_dict["value"]
                if value_str == ".":
                    continue
                try:
                    value = float(value_str)
                except (ValueError, TypeError):
                    continue
                if not math.isfinite(value):
                    continue
                obs_date = date.fromisoformat(obs_dict["date"])
                if (start is not None and obs_date < start) or (end is not None and obs_date > end):
                    continue

                start_label = obs_dict.get("realtime_start")
                end_label = obs_dict.get("realtime_end")
                realtime_start = date.fromisoformat(start_label) if start_label else None
                realtime_end = date.fromisoformat(end_label) if end_label else None
                if (realtime_start is not None and realtime_start > asof_date) or (
                    realtime_end is not None and realtime_end < asof_date
                ):
                    raise ValueError("FRED observation is outside the requested real-time period")

                obs = PITObservation(
                    series_key=metadata.series_key if metadata else series_id,
                    source="FRED_ALFRED",
                    source_series_id=series_id,
                    asof_date=asof_date,
                    vintage_date=selected_vintage,
                    obs_date=obs_date,
                    value=value,
                    value_raw=value_str,
                    frequency=metadata.frequency if metadata else "",
                    units=metadata.units if metadata else None,
                    seasonal_adjustment=metadata.seasonal_adjustment if metadata else None,
                    realtime_start=realtime_start,
                    realtime_end=realtime_end,
                    ingested_at=ingested_at,
                    provenance={"realtime_start": start_label},
                )
                observations.append(obs)
            return observations
        except SourceFetchError:
            raise
        except Exception as e:
            raise SourceFetchError("FRED_ALFRED", original_error=e) from e

    def _request_with_retry(
        self, url: str, params: dict[str, str], max_retries: int = 3
    ) -> requests.Response:
        for attempt in range(max_retries):
            try:
                response = self._session.get(url, params=params, timeout=30)
                response.raise_for_status()
                return response
            except requests.exceptions.RequestException:
                if attempt == max_retries - 1:
                    raise
                time.sleep(2**attempt)
        raise SourceFetchError("FRED_ALFRED", "Max retries exceeded")

    def fetch_revision_periods(
        self, series_id: str, *, start: date, end: date, through: date,
    ) -> list[dict[str, Any]]:
        """Read bounded observations without clipping their original release dates."""
        try:
            rows = self._request_rows(
                f"{self.BASE_URL}/series/observations",
                {
                    "series_id": series_id,
                    "api_key": self._api_key,
                    "file_type": "json",
                    "output_type": "1",
                    "realtime_start": "1776-07-04",
                    "realtime_end": through.isoformat(),
                    "observation_start": start.isoformat(),
                    "observation_end": end.isoformat(),
                },
                "observations",
                verify_pagination=True,
            )
        except requests.RequestException:
            raise SourceFetchError("FRED_ALFRED", "ALFRED revision period request failed") from None
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError("ALFRED observations must be objects")
        return rows

    def _request_rows(
        self, url: str, params: dict[str, str], key: str, *, verify_pagination: bool = False,
    ) -> list[Any]:
        rows: list[Any] = []
        expected_count = None
        while True:
            request_params = {**params, "offset": str(len(rows))} if rows else params
            payload = self._request_with_retry(url, request_params).json()
            if verify_pagination:
                if not isinstance(payload, dict) or not isinstance(payload.get(key), list):
                    raise ValueError(f"Missing FRED page rows for {key}")
                count = payload.get("count")
                if (
                    type(count) is not int or count < 0
                    or type(payload.get("offset")) is not int
                    or len(rows) + len(payload[key]) > count
                    or (expected_count is not None and count != expected_count)
                ):
                    raise ValueError(f"Inconsistent FRED pagination for {key}")
                expected_count = count
            if int(payload.get("offset", len(rows))) != len(rows):
                raise ValueError(f"Unexpected FRED page offset for {key}")
            page = payload.get(key, [])
            rows.extend(page)
            if len(rows) >= int(payload.get("count", len(rows))):
                return rows
            if not page:
                raise ValueError(f"FRED pagination ended before all {key} were returned")
