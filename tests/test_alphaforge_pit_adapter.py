from datetime import date

import pandas as pd
import pytest

from alphaforge.data.context import DataContext
from alphaforge.pit.adapters.alphaforge_adapter import AlphaForgePITAdapter
from alphaforge.pit.exceptions import PITValidationWarning
from alphaforge.pit.observation import SeriesMetadata
from alphaforge.store.duckdb_parquet import DuckDBParquetStore


def test_storage_adapter_matches_single_and_batch_day_queries(tmp_path):
    ctx = DataContext(sources={}, calendars={}, store=DuckDBParquetStore(str(tmp_path)))
    adapter = AlphaForgePITAdapter(ctx)
    rows = pd.DataFrame({
        "series_key": ["canonical.x"] * 3,
        "obs_date": pd.to_datetime(["2024-03-31T20:00Z"] * 3, utc=True),
        "asof_utc": pd.to_datetime(
            ["2024-04-01T10:00Z", "2024-04-02T10:00Z", "2024-04-03T00:00Z"], utc=True
        ),
        "value": [1.0, None, 3.0],
    })
    with pytest.warns(PITValidationWarning):
        ctx.pit.upsert_pit_observations(rows, strict="warn")
    metadata = SeriesMetadata("canonical.x", "US", "provider", "raw.x", "Q", "DISCRETE_VINTAGES_SNAP")
    obs_day = date(2024, 3, 31)
    start, end = date(2024, 3, 1), obs_day

    early = adapter.fetch_asof("raw.x", date(2024, 4, 1), start, end, metadata=metadata)
    assert [(row.series_key, row.obs_date, row.value) for row in early] == [
        ("canonical.x", obs_day, 1.0)
    ]
    cutoff = date(2024, 4, 2)
    invalidated = adapter.fetch_asof("raw.x", cutoff, start, end, metadata=metadata)
    batch = adapter.fetch_asof_many(
        series_keys=["raw.x"], asof_date=cutoff, start=start, end=end,
        metadata_by_key={"raw.x": metadata}, ingest_from_ctx_source=False,
    )
    for result in (invalidated, batch["raw.x"]):
        assert len(result) == 1 and pd.isna(result[0].value)
        assert result[0].obs_date == obs_day
    listing = adapter.list_pit_observations_asof(
        series_key="canonical.x", obs_date=obs_day, asof_date=cutoff,
    )
    assert listing["value"].iloc[0] == 1.0
    assert pd.isna(listing["value"].iloc[1])


def test_storage_adapter_ref_methods_honor_metadata_anchor(tmp_path):
    ctx = DataContext(sources={}, calendars={}, store=DuckDBParquetStore(str(tmp_path)))
    adapter = AlphaForgePITAdapter(ctx)
    ctx.pit.upsert_pit_observations(pd.DataFrame({
        "series_key": ["canonical.x"],
        "obs_date": pd.to_datetime(["2024-01-01"], utc=True),
        "asof_utc": pd.to_datetime(["2024-04-01T10:00Z"], utc=True),
        "value": [1.0],
    }))
    metadata = SeriesMetadata("canonical.x", "US", "provider", "raw.x", "Q",
                              "DISCRETE_VINTAGES_SNAP", obs_date_anchor="start")
    cutoff = date(2024, 4, 1)
    snapshot = adapter.fetch_asof_ref("raw.x", cutoff, "2024Q1", "2024Q1", metadata=metadata)
    assert [(row.obs_date, row.value) for row in snapshot] == [(date(2024, 1, 1), 1.0)]
    timeline = adapter.fetch_revisions_ref("raw.x", "2024Q1", end_asof=cutoff, metadata=metadata)
    assert timeline.to_dict() == {pd.Timestamp("2024-04-01T10:00Z"): 1.0}
