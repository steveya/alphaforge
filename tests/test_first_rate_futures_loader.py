from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event, current_thread

import pandas as pd
import pytest

from alphaforge.data.query import Query
from alphaforge.futures import (
    FirstRateFuturesConfig,
    FirstRateFuturesLoader,
    build_first_rate_futures_context,
)
from alphaforge.futures.adapter import FirstRateFuturesAdapter


def _write_contract(path: Path, rows: list[str]) -> None:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _make_roll_source_dir(base: Path) -> tuple[Path, Path]:
    source_dir = base / "source"
    artifact_root = base / "artifacts"
    source_dir.mkdir()

    rows_m = [
        "2024-06-16 18:00:00,100,101,99,100,10",
        "2024-06-16 18:05:00,100,101,100,101,10",
        "2024-06-17 16:55:00,101,102,100,102,10",
        "2024-06-17 18:00:00,102,103,101,103,50",
        "2024-06-17 18:05:00,103,104,102,104,50",
        "2024-06-18 16:55:00,104,105,103,105,50",
        "2024-06-18 18:00:00,105,106,104,106,20",
        "2024-06-18 18:05:00,106,107,105,107,20",
        "2024-06-19 16:55:00,107,108,106,108,20",
    ]
    rows_u = [
        "2024-06-17 18:00:00,200,201,199,200,60",
        "2024-06-17 18:05:00,200,202,200,201,60",
        "2024-06-18 16:55:00,201,203,201,202,60",
        "2024-06-18 18:00:00,202,204,202,203,70",
        "2024-06-18 18:05:00,203,205,203,204,70",
        "2024-06-19 16:55:00,204,206,204,205,70",
        "2024-06-19 18:00:00,205,207,205,206,80",
        "2024-06-19 18:05:00,206,208,206,207,80",
        "2024-06-20 16:55:00,207,209,207,208,80",
    ]

    _write_contract(source_dir / "ES_M24_5min.txt", rows_m)
    _write_contract(source_dir / "ES_U24_5min.txt", rows_u)
    return source_dir, artifact_root


def test_loader_rejects_empty_directory(tmp_path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    loader = FirstRateFuturesLoader(
        FirstRateFuturesConfig(source_dir=source_dir, artifact_root=tmp_path / "artifacts")
    )

    with pytest.raises(ValueError, match="No contract files found"):
        loader.ingest()


def test_loader_rejects_nested_directories(tmp_path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "nested").mkdir()
    loader = FirstRateFuturesLoader(
        FirstRateFuturesConfig(source_dir=source_dir, artifact_root=tmp_path / "artifacts")
    )

    with pytest.raises(ValueError, match="Expected a flat source_dir"):
        loader.ingest()


def test_loader_rejects_invalid_filename(tmp_path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _write_contract(source_dir / "bad_name.txt", ["2024-06-16 18:00:00,1,1,1,1,1"])
    loader = FirstRateFuturesLoader(
        FirstRateFuturesConfig(source_dir=source_dir, artifact_root=tmp_path / "artifacts")
    )

    with pytest.raises(ValueError, match="Invalid First Rate contract filenames"):
        loader.ingest()


def test_loader_rejects_unsupported_root(tmp_path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _write_contract(
        source_dir / "TOOLONG_H24_5min.txt",
        ["2024-06-16 18:00:00,1,1,1,1,1"],
    )
    loader = FirstRateFuturesLoader(
        FirstRateFuturesConfig(source_dir=source_dir, artifact_root=tmp_path / "artifacts")
    )

    with pytest.raises(ValueError, match="Unsupported futures roots"):
        loader.ingest()


def test_loader_converts_eastern_to_utc_and_assigns_session_date(tmp_path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _write_contract(
        source_dir / "ES_H24_5min.txt",
        ["2024-03-10 18:00:00,1,2,1,2,3"],
    )
    loader = FirstRateFuturesLoader(
        FirstRateFuturesConfig(source_dir=source_dir, artifact_root=tmp_path / "artifacts")
    )

    loader.ingest()
    sparse = pd.read_parquet(tmp_path / "artifacts" / "contract_5m_sparse" / "data.parquet")

    assert sparse.loc[0, "bar_start_utc"] == pd.Timestamp("2024-03-10 22:00:00+00:00")
    assert sparse.loc[0, "available_at_utc"] == pd.Timestamp("2024-03-10 22:05:00+00:00")
    assert sparse.loc[0, "session_date"] == pd.Timestamp("2024-03-11")


def test_loader_builds_dense_eod_and_continuous_outputs(tmp_path) -> None:
    source_dir, artifact_root = _make_roll_source_dir(tmp_path)
    loader = FirstRateFuturesLoader(
        FirstRateFuturesConfig(source_dir=source_dir, artifact_root=artifact_root)
    )

    loader.ingest()

    dense = pd.read_parquet(artifact_root / "contract_5m_dense" / "data.parquet")
    gap_row = dense[
        (dense["contract_id"] == "ES_M24")
        & (dense["bar_start_utc"] == pd.Timestamp("2024-06-16 22:10:00+00:00"))
    ].iloc[0]
    assert bool(gap_row["is_synthetic_bar"]) is True
    assert float(gap_row["volume"]) == 0.0
    assert float(gap_row["open"]) == 101.0
    assert float(gap_row["close"]) == 101.0

    contract_eod = pd.read_parquet(artifact_root / "contract_eod" / "data.parquet")
    first_session = contract_eod[
        (contract_eod["contract_id"] == "ES_M24")
        & (contract_eod["session_date"] == pd.Timestamp("2024-06-17"))
    ].iloc[0]
    assert float(first_session["open"]) == 100.0
    assert float(first_session["close"]) == 102.0
    assert int(first_session["bar_count"]) == 276
    assert int(first_session["observed_bar_count"]) == 3
    assert bool(first_session["is_partial_session"]) is False

    schedule = pd.read_parquet(artifact_root / "roll_schedules" / "data.parquet")
    assert schedule["active_contract_id"].tolist() == ["ES_M24", "ES_U24"]
    assert schedule["start_session_date"].tolist() == [
        pd.Timestamp("2024-06-17"),
        pd.Timestamp("2024-06-20"),
    ]

    continuous_exec = pd.read_parquet(
        artifact_root / "continuous_5m_execution" / "data.parquet"
    )
    first_u24_row = continuous_exec[
        continuous_exec["active_contract_id"] == "ES_U24"
    ].sort_values("available_at_utc").iloc[0]
    assert bool(first_u24_row["roll_flag"]) is True
    assert first_u24_row["session_date"] == pd.Timestamp("2024-06-20")

    continuous_eod = pd.read_parquet(
        artifact_root / "continuous_eod_research" / "data.parquet"
    )
    assert continuous_eod["active_contract_id"].tolist() == [
        "ES_M24",
        "ES_M24",
        "ES_M24",
        "ES_U24",
    ]
    assert float(continuous_eod.iloc[-1]["adjustment_factor"]) > 1.0
    assert float(continuous_eod.iloc[0]["cumulative_adjustment_factor"]) > 1.0


def test_context_adapter_reads_manifest_and_fetches_data(tmp_path) -> None:
    source_dir, artifact_root = _make_roll_source_dir(tmp_path)
    cfg = FirstRateFuturesConfig(source_dir=source_dir, artifact_root=artifact_root)
    FirstRateFuturesLoader(cfg).ingest()

    ctx = build_first_rate_futures_context(cfg)
    adapter = ctx.adapters["first_rate_futures"]

    assert adapter.list_entities("futures.continuous_eod_research") == ["ES"]

    result = ctx.load(
        "futures.continuous_eod_research",
        columns=["close", "active_contract_id"],
        entities=["ES"],
        start="2024-06-17T00:00:00Z",
        end="2024-06-21T00:00:00Z",
    )

    assert result.dataset == "futures.continuous_eod_research"
    assert result.source == "first_rate_futures"
    assert result.is_pit is False
    assert result.data["series_key"].tolist() == ["ES", "ES", "ES", "ES"]
    assert result.data["active_contract_id"].tolist()[-1] == "ES_U24"
    manifest = adapter.get_acquisition_manifest(result.dataset)
    assert result.acquisitions[0].manifest == manifest
    assert manifest.payload_kind == "published_parquet"
    assert manifest.retention == "current_publication"
    assert manifest.result_kind == "observations"
    assert manifest.availability_basis == "none"
    assert manifest.availability_precision == "none"
    assert manifest.observed_entities == ("ES",)
    assert manifest.payload_sha256 == sha256(
        (artifact_root / "continuous_eod_research/data.parquet").read_bytes()
    ).hexdigest()


def test_futures_legacy_writer_cannot_attach_receipt_for_replaced_parquet(tmp_path):
    source_dir, artifact_root = _make_roll_source_dir(tmp_path)
    config = FirstRateFuturesConfig(source_dir, artifact_root)
    artifacts = FirstRateFuturesLoader(config).ingest()
    dataset = "futures.contract_5m_sparse"
    adapter = FirstRateFuturesAdapter(artifact_root)
    previous = adapter.get_acquisition_manifest(dataset)
    assert previous is not None

    # An older writer can replace the Parquet without knowing the receipt path.
    path = artifacts.dataset_paths[dataset]
    pd.read_parquet(path).assign(close=999).to_parquet(path, index=False)
    result = adapter.fetch(Query(dataset, ["close"]))
    assert set(result.data["close"]) == {999}
    assert result.acquisitions[0].manifest is None
    assert adapter.get_acquisition_manifest(dataset) is None


def test_futures_adapter_contract_and_empty_projection(tmp_path):
    from alphaforge.data.query import Query

    source_dir, artifact_root = _make_roll_source_dir(tmp_path)
    cfg = FirstRateFuturesConfig(source_dir=source_dir, artifact_root=artifact_root)
    FirstRateFuturesLoader(cfg).ingest()
    adapter = build_first_rate_futures_context(cfg).adapters["first_rate_futures"]
    table = "futures.continuous_eod_research"
    contract = adapter.describe(table)
    assert contract.result_kind == "observations"
    assert contract.entity_discovery == "catalog"
    assert "raw_close" in contract.columns
    for extras in ({"asof": "2024-06-21"}, {"vintage": "first"}, {"grid": "monthly"}):
        with pytest.raises(ValueError):
            adapter.fetch(Query(table, ["close"], **extras))
    with pytest.raises(ValueError):
        adapter.fetch(Query(table, ["bogus"]))
    empty = adapter.fetch(Query(table, ["close"], entities=[]))
    assert empty.data.empty
    assert list(empty.data) == ["series_key", "obs_date", "close"]
    assert empty.result_kind == "observations"


def test_futures_local_artifact_rejects_unsupported_freshness(tmp_path):
    from datetime import timedelta

    from alphaforge.data.contracts import FetchPolicy, UnsupportedOperationError
    from alphaforge.data.query import Query
    from alphaforge.futures.adapter import FirstRateFuturesAdapter

    adapter = FirstRateFuturesAdapter(tmp_path)
    query = Query("futures.contract_eod", ["close"])
    with pytest.raises(UnsupportedOperationError, match="max_age"):
        adapter.fetch(query, policy=FetchPolicy(max_age=timedelta(days=1)))


@pytest.mark.parametrize(
    ("opening", "closing", "utc_open", "utc_close"),
    [
        ("2024-03-10 18:00:00", "2024-03-11 16:55:00", "2024-03-10 22:00Z", "2024-03-11 21:00Z"),
        ("2024-11-03 18:00:00", "2024-11-04 16:55:00", "2024-11-03 23:00Z", "2024-11-04 22:00Z"),
    ],
)
def test_futures_session_open_and_close_follow_wall_clock_after_dst(
    tmp_path, opening, closing, utc_open, utc_close,
):
    source = tmp_path / "source"
    source.mkdir()
    _write_contract(source / "ES_M24_5min.txt", [f"{opening},111,112,100,110,30", f"{closing},100,101,90,99,10"])
    archives = FirstRateFuturesLoader(FirstRateFuturesConfig(source, tmp_path / "artifacts")).ingest()
    eod = pd.read_parquet(archives.dataset_paths["futures.contract_eod"])

    assert eod.session_open_utc.tolist() == [pd.Timestamp(utc_open)]
    assert eod.session_close_utc.tolist() == [pd.Timestamp(utc_close)]
    assert eod.high.tolist() == [112.0]
    assert eod.volume.tolist() == [40.0]
    assert eod.expected_bar_count.tolist() == [276]
    assert eod.observed_bar_count.tolist() == [2]
    assert eod.is_partial_session.tolist() == [False]


def test_futures_source_timezone_is_independent_of_venue_clock(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_contract(source / "ES_M24_5min.txt", ["2024-06-16 22:00:00,1,2,1,2,3"])
    config = FirstRateFuturesConfig(source, tmp_path / "artifacts", source_timezone="UTC")
    FirstRateFuturesLoader(config).ingest()
    ctx = build_first_rate_futures_context(config)

    rows = ctx.load("futures.contract_5m_sparse", columns=["session_date"]).data
    assert rows.obs_date.tolist() == [pd.Timestamp("2024-06-16 22:05Z")]
    assert rows.session_date.tolist() == [pd.Timestamp("2024-06-17")]


@pytest.mark.parametrize(
    ("row", "error"),
    [
        ("2024-03-12 12:00:00,100,102,99,101", "Expected 6 columns"),
        ("2024-03-12 12:00:00,100,102,99,101,", "finite"),
        ("2024-03-12 12:00:00,100,102,99,101,1,2", "Expected 6 columns"),
    ],
)
def test_futures_reject_malformed_ohlcv_instead_of_filling_volume(tmp_path, row, error):
    source = tmp_path / "source"
    source.mkdir()
    _write_contract(source / "ES_M24_5min.txt", [row])
    config = FirstRateFuturesConfig(source, tmp_path / "artifacts")

    with pytest.raises(ValueError, match=error):
        FirstRateFuturesLoader(config).ingest()
    assert not config.artifact_root.exists()


@pytest.mark.parametrize("legacy_artifact", [False, True])
def test_futures_adapter_preserves_schema_for_empty_artifacts(tmp_path, legacy_artifact):
    source = tmp_path / "source"
    source.mkdir()
    _write_contract(source / "ES_M24_5min.txt", ["2024-03-12 17:15:00,1,2,1,2,3"])
    config = FirstRateFuturesConfig(source, tmp_path / "artifacts")
    artifacts = FirstRateFuturesLoader(config).ingest()
    table = "futures.contract_eod"
    path = artifacts.dataset_paths[table]
    if legacy_artifact:
        pd.DataFrame().to_parquet(path, index=False)
    else:
        assert "close" in pd.read_parquet(path).columns
    ctx = build_first_rate_futures_context(config)

    assert ctx.adapters["first_rate_futures"].list_entities(table) == []
    rows = ctx.load(table, columns=["close"], start="2024-03-12").data
    assert rows.empty
    assert rows.columns.tolist() == ["series_key", "obs_date", "close"]


def test_futures_roll_keeps_active_contract_when_successor_has_no_later_session(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_contract(source / "ES_M24_5min.txt", [
        "2024-03-12 12:00:00,110,112,109,111,30",
        "2024-03-13 12:00:00,110,112,109,111,30",
    ])
    _write_contract(source / "ES_U24_5min.txt", ["2024-03-12 12:00:00,100,101,90,99,10"])
    config = FirstRateFuturesConfig(source, tmp_path / "artifacts")
    artifacts = FirstRateFuturesLoader(config).ingest()
    ctx = build_first_rate_futures_context(config)

    schedule = pd.read_parquet(artifacts.roll_schedule_path)
    assert schedule.active_contract_id.tolist() == ["ES_M24"]
    assert schedule.end_session_date.tolist() == [pd.Timestamp("2024-03-13")]
    rows = ctx.load("futures.continuous_eod_research", columns=["active_contract_id", "close"]).data
    assert rows.active_contract_id.tolist() == ["ES_M24", "ES_M24"]


def test_futures_dense_grid_ignores_off_grid_bars_and_preserves_observed_counts(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_contract(source / "ES_M24_5min.txt", [
        "2024-03-12 11:02:00,90,99,90,99,20",
        "2024-03-12 11:10:00,100,101,100,101,30",
        "2024-03-12 11:20:00,101,102,100,101,40",
        "2024-03-13 17:15:00,110,112,109,111,90",
        "2024-03-14 11:20:00,100,101,90,99,10",
    ])
    config = FirstRateFuturesConfig(source, tmp_path / "artifacts")
    artifacts = FirstRateFuturesLoader(config).ingest()

    sparse = pd.read_parquet(artifacts.dataset_paths["futures.contract_5m_sparse"])
    assert len(sparse) == 5
    eod = pd.read_parquet(artifacts.dataset_paths["futures.contract_eod"])
    assert eod.session_date.tolist() == [pd.Timestamp("2024-03-12"), pd.Timestamp("2024-03-14")]
    assert eod.open.tolist() == [100.0, 101.0]
    assert eod.observed_bar_count.tolist() == [2, 1]


def test_futures_roll_crossover_requires_consecutive_shared_sessions(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_contract(source / "ES_M24_5min.txt", [
        f"2024-03-{day} 12:00:00,10,12,9,11,10" for day in ["11", "12", "13", "14", "15"]
    ])
    _write_contract(source / "ES_U24_5min.txt", [
        f"2024-03-{day} 12:00:00,20,21,19,20,30" for day in ["11", "13", "14", "15"]
    ])
    config = FirstRateFuturesConfig(source, tmp_path / "artifacts")

    artifacts = FirstRateFuturesLoader(config).ingest()
    schedule = pd.read_parquet(artifacts.roll_schedule_path)
    assert schedule.roll_trigger_session_date.iloc[0] == pd.Timestamp("2024-03-14")
    assert schedule.start_session_date.iloc[1] == pd.Timestamp("2024-03-15")


@pytest.mark.parametrize("successor_price", [0.0, 1.0])
def test_futures_preserves_ohlc_when_ratio_adjustment_would_cross_zero(tmp_path, successor_price):
    source = tmp_path / "source"
    source.mkdir()
    _write_contract(source / "CL_M24_5min.txt", ["2024-03-12 12:00:00,-1,-0.5,-1.5,-1,30"])
    _write_contract(source / "CL_U24_5min.txt", [f"2024-03-13 12:00:00,{successor_price},2,0,1,20"])
    config = FirstRateFuturesConfig(source, tmp_path / "artifacts")

    artifacts = FirstRateFuturesLoader(config).ingest()
    eod = pd.read_parquet(artifacts.dataset_paths["futures.continuous_eod_research"])
    assert eod.adjustment_factor.tolist() == [1.0, 1.0]
    assert eod.high.iloc[0] == -0.5
    assert eod.low.iloc[0] == -1.5


def test_futures_failed_artifact_serialization_preserves_previous_data(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    path = source / "ES_M24_5min.txt"
    _write_contract(path, ["2024-03-12 12:00:00,10,12,9,11,10"])
    config = FirstRateFuturesConfig(source, tmp_path / "artifacts")
    loader = FirstRateFuturesLoader(config)
    loader.ingest()

    _write_contract(path, ["2024-03-12 12:00:00,20,21,19,20,30"])
    original_to_parquet = pd.DataFrame.to_parquet

    def write_with_failure(frame, output, *args, **kwargs):
        if Path(output).parent.name == "contract_5m_dense":
            raise OSError("write interrupted")
        return original_to_parquet(frame, output, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", write_with_failure)
    with pytest.raises(OSError, match="write interrupted"):
        loader.ingest()

    ctx = build_first_rate_futures_context(config)
    for table in ["futures.contract_5m_sparse", "futures.contract_5m_dense"]:
        assert ctx.load(table, columns=["close"]).data.close.tolist() == [11.0]


@pytest.mark.parametrize("previous_run", [False, True])
def test_futures_rolls_back_when_a_later_artifact_cannot_be_published(tmp_path, monkeypatch, previous_run):
    source = tmp_path / "source"
    source.mkdir()
    path = source / "ES_M24_5min.txt"
    config = FirstRateFuturesConfig(source, tmp_path / "artifacts")
    loader = FirstRateFuturesLoader(config)
    if previous_run:
        _write_contract(path, ["2024-03-12 12:00:00,10,12,9,11,10"])
        loader.ingest()
    previous_files = {
        file.relative_to(config.artifact_root): file.read_bytes()
        for file in config.artifact_root.glob("*/*.parquet")
    }

    _write_contract(path, ["2024-03-13 12:00:00,20,21,19,20,30"])
    original_replace = Path.replace

    def replace_with_failure(temporary, destination):
        if Path(destination).parent.name == "manifests":
            raise OSError("manifest replacement interrupted")
        return original_replace(temporary, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", replace_with_failure)
        with pytest.raises(OSError, match="manifest replacement interrupted"):
            loader.ingest()

    assert {
        file.relative_to(config.artifact_root): file.read_bytes()
        for file in config.artifact_root.glob("*/*.parquet")
    } == previous_files
    ctx = build_first_rate_futures_context(config)
    expected = [11.0] if previous_run else []
    assert ctx.load("futures.contract_5m_dense", columns=["close"]).data.close.tolist() == expected

    loader.ingest()
    assert ctx.load("futures.contract_5m_dense", columns=["close"]).data.close.tolist() == [20.0]


def test_futures_concurrent_publications_cannot_interleave(tmp_path, monkeypatch):
    root = tmp_path / "artifacts"
    loaders = []
    for name, close in [("first", 11), ("second", 21)]:
        source = tmp_path / name
        source.mkdir()
        _write_contract(source / "ES_M24_5min.txt", [f"2024-03-12 12:00:00,{close},{close},9,{close},10"])
        loaders.append(FirstRateFuturesLoader(FirstRateFuturesConfig(source, root)))

    first_publishing = Event()
    release_first = Event()
    second_staged = Event()
    second_publishing = Event()
    reader_started = Event()
    reader_finished = Event()
    original_to_parquet = pd.DataFrame.to_parquet
    original_replace = Path.replace

    def record_staging(frame, output, *args, **kwargs):
        result = original_to_parquet(frame, output, *args, **kwargs)
        if current_thread().name.startswith("second") and Path(output).parent.name == "manifests":
            second_staged.set()
        return result

    def pause_first_publication(temporary, destination):
        if Path(destination).parent.name == "contract_5m_dense":
            if current_thread().name.startswith("first"):
                first_publishing.set()
                assert release_first.wait(5)
            else:
                second_publishing.set()
        return original_replace(temporary, destination)

    def read_catalog():
        reader_started.set()
        entities = FirstRateFuturesAdapter(root).list_entities("futures.contract_5m_sparse")
        reader_finished.set()
        return entities

    monkeypatch.setattr(pd.DataFrame, "to_parquet", record_staging)
    monkeypatch.setattr(Path, "replace", pause_first_publication)
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="first") as first,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="second") as second,
        ThreadPoolExecutor(max_workers=1) as reader,
    ):
        first_run = first.submit(loaders[0].ingest)
        try:
            assert first_publishing.wait(5)
            second_run = second.submit(loaders[1].ingest)
            assert second_staged.wait(5)
            reader_run = reader.submit(read_catalog)
            assert reader_started.wait(5)
            assert not reader_finished.wait(0.15)
            assert not second_publishing.wait(0.15)
        finally:
            release_first.set()
        first_run.result(timeout=5)
        artifacts = second_run.result(timeout=5)
        assert reader_run.result(timeout=5) == ["ES_M24"]

    for table in ["futures.contract_5m_sparse", "futures.contract_5m_dense"]:
        assert pd.read_parquet(artifacts.dataset_paths[table]).close.tolist() == [21.0]


_INTERRUPT_FIRST_RATE = """
import os
import sys
from pathlib import Path
from alphaforge.futures import FirstRateFuturesConfig, FirstRateFuturesLoader
from alphaforge.futures.adapter import FirstRateFuturesAdapter

source, root = map(Path, sys.argv[1:3])
mode = sys.argv[3]
replace = Path.replace

def interrupt(path, destination):
    parent = Path(destination).parent.name
    if mode == 'publish' and parent == 'manifests':
        os._exit(47)
    if mode == 'recover' and parent == 'continuous_eod_research':
        os._exit(47)
    if mode == 'publish_receipt' and Path(destination).name == 'acquisitions.json':
        replace(path, destination)
        os._exit(47)
    return replace(path, destination)

Path.replace = interrupt
if mode in ('publish', 'publish_receipt'):
    FirstRateFuturesLoader(FirstRateFuturesConfig(source, root)).ingest()
else:
    FirstRateFuturesAdapter(root).list_entities('futures.contract_5m_dense')
"""


@pytest.mark.parametrize("recover_with", ["fetch", "catalog_after_another_crash", "writer", "after_receipt"])
def test_futures_restart_recovers_interrupted_publication(tmp_path, recover_with):
    source = tmp_path / "source"
    source.mkdir()
    path = source / "ES_M24_5min.txt"
    root = tmp_path / "artifacts"
    config = FirstRateFuturesConfig(source, root)
    loader = FirstRateFuturesLoader(config)
    _write_contract(path, ["2024-03-12 12:00:00,10,12,9,11,10"])
    artifacts = loader.ingest()
    previous_files = {
        file.relative_to(root): file.read_bytes()
        for pattern in ("*/*.parquet", "manifests/acquisitions.json")
        for file in root.glob(pattern)
    }
    _write_contract(path, ["2024-03-13 12:00:00,20,21,19,20,30"])
    table = "futures.contract_5m_dense"
    pending = root / ".first-rate.pending"

    def interrupt(mode):
        result = subprocess.run(
            [sys.executable, "-c", _INTERRUPT_FIRST_RATE, str(source), str(root), mode],
            capture_output=True, check=False, timeout=15,
        )
        assert result.returncode == 47, result.stderr.decode()
        assert pending.exists()

    interrupt("publish_receipt" if recover_with == "after_receipt" else "publish")
    assert pd.read_parquet(artifacts.dataset_paths[table]).close.tolist() == [20.0]
    if recover_with == "after_receipt":
        receipt_path = Path("manifests/acquisitions.json")
        assert (root / receipt_path).read_bytes() != previous_files[receipt_path]
    else:
        assert artifacts.manifest_path.read_bytes() == previous_files[artifacts.manifest_path.relative_to(root)]

    ctx = build_first_rate_futures_context(config)
    if recover_with == "catalog_after_another_crash":
        interrupt("recover")
        assert artifacts.roll_schedule_path.read_bytes() == previous_files[artifacts.roll_schedule_path.relative_to(root)]
        assert ctx.adapters["first_rate_futures"].list_entities(table) == ["ES_M24"]
    elif recover_with == "writer":
        _write_contract(path, ["2024-03-14 12:00:00,30,31,29,30,30"])
        loader.ingest()
        assert ctx.load(table, columns=["close"]).data.close.tolist() == [30.0]
    else:
        assert ctx.load(table, columns=["close"]).data.close.tolist() == [11.0]
    assert not pending.exists()
    if recover_with != "writer":
        assert {
            file.relative_to(root): file.read_bytes()
            for pattern in ("*/*.parquet", "manifests/acquisitions.json")
            for file in root.glob(pattern)
        } == previous_files


@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX directory permissions")
def test_futures_adapter_reads_a_complete_read_only_archive(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_contract(source / "ES_M24_5min.txt", ["2024-03-12 12:00:00,10,12,9,11,10"])
    root = tmp_path / "artifacts"
    config = FirstRateFuturesConfig(source, root)
    FirstRateFuturesLoader(config).ingest()
    root.chmod(0o555)
    try:
        ctx = build_first_rate_futures_context(config)
        table = "futures.contract_5m_sparse"
        assert "close" in ctx.describe(table).columns
        assert ctx.adapters["first_rate_futures"].list_entities(table) == ["ES_M24"]
        assert ctx.load(table, columns=["close"]).data.close.tolist() == [11.0]
        assert not (root / ".first-rate.lock").exists()
    finally:
        root.chmod(0o755)
