from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from alphaforge.data.query import Query
from alphaforge.data.schema import TableSchema

from .finalize import empty_frame_for_schema, finalize_public_frame, frame_from_records
from .http import CachedHttpClient, HttpAcquisition


class PublicWebSourceBase:
    name: str

    def __init__(
        self,
        *,
        http_client: CachedHttpClient | None = None,
        cache_dir: str | Path | None = None,
        now_fn: Callable[[], pd.Timestamp] | None = None,
    ) -> None:
        self._http = http_client or CachedHttpClient(cache_dir=cache_dir)
        self._now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))

    def _default_table(self) -> str:
        table = getattr(self, "TABLE", None)
        if not isinstance(table, str) or not table:
            raise AttributeError(f"{type(self).__name__} must define TABLE")
        return table

    def schemas(self) -> dict[str, TableSchema]:
        raise NotImplementedError

    def _schema(self, table: str | None = None) -> TableSchema:
        resolved_table = table or self._default_table()
        return self.schemas()[resolved_table]

    def _require_table(self, q: Query, expected: str | None = None) -> str:
        resolved_expected = expected or self._default_table()
        if q.table != resolved_expected:
            raise ValueError(f"Unknown table: {q.table}")
        return resolved_expected

    def _require_entities(self, q: Query, *, error_message: str) -> list[str]:
        if q.entities is None:
            raise ValueError(error_message)
        return list(dict.fromkeys(str(entity) for entity in q.entities))

    def _now_utc(self) -> pd.Timestamp:
        now = pd.Timestamp(self._now_fn())
        if now.tzinfo is None:
            return now.tz_localize("UTC")
        return now.tz_convert("UTC")

    def _get_response(
        self, *, url: str, source: str, artifact_name: str, **kwargs: Any
    ) -> tuple[bytes, pd.Timestamp]:
        """Read payload and availability without bypassing a custom bytes reader."""
        payload, retrieved_at, _ = self._get_response_with_receipt(
            url=url, source=source, artifact_name=artifact_name, **kwargs,
        )
        return payload, retrieved_at

    def _get_response_with_receipt(
        self, *, url: str, source: str, artifact_name: str, **kwargs: Any
    ) -> tuple[bytes, pd.Timestamp, HttpAcquisition | None]:
        client = self._http
        read_bytes = client.get_bytes
        read_response = getattr(client, "get_response", None)
        if callable(read_response) and (
            not isinstance(client, CachedHttpClient)
            or getattr(read_bytes, "__func__", None) is CachedHttpClient._default_get_bytes
            or getattr(read_response, "__func__", None) is not CachedHttpClient._default_get_response
        ):
            response = read_response(url=url, source=source, artifact_name=artifact_name, **kwargs)
            retrieved_at = pd.Timestamp(response.retrieved_at)
            if pd.isna(retrieved_at) or retrieved_at.tzinfo is None:
                raise ValueError("HTTP acquisition requires a timezone-aware retrieval time")
            receipt = response if isinstance(response, HttpAcquisition) else None
            return response.payload, retrieved_at.tz_convert("UTC"), receipt

        payload = read_bytes(url=url, source=source, artifact_name=artifact_name, **kwargs)
        return payload, self._now_utc(), None

    def _asof_utc(self, _query: Query) -> pd.Timestamp:
        """Conservative availability for current artifacts without release metadata."""
        return self._now_utc()

    def _empty_frame(
        self,
        schema: TableSchema,
        *,
        time_col: str | None = None,
        entity_col: str | None = None,
    ) -> pd.DataFrame:
        return empty_frame_for_schema(schema, time_col=time_col, entity_col=entity_col)

    def _frame_from_records(
        self,
        records: Sequence[dict] | Iterable[dict],
        *,
        schema: TableSchema,
        time_col: str | None = None,
        entity_col: str | None = None,
    ) -> pd.DataFrame:
        return frame_from_records(
            records,
            schema=schema,
            time_col=time_col,
            entity_col=entity_col,
        )

    def _finalize(
        self,
        df: pd.DataFrame,
        *,
        q: Query,
        schema: TableSchema,
        time_col: str | None = None,
        entity_col: str | None = None,
        sort_by: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        return finalize_public_frame(
            df,
            q=q,
            schema=schema,
            time_col=time_col,
            entity_col=entity_col,
            sort_by=sort_by,
        )
