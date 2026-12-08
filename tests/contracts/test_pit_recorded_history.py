from dataclasses import replace

import duckdb
import pandas as pd
import pytest

from alphaforge import (
    PITAccessor,
    PITContractError,
    PITCutoff,
    PITObservationBounds,
    PITRecordedHistory,
    PITSelectionRequest,
    SnapshotSeriesSpec,
    ingest_fetch_result,
)
from alphaforge.data.acquisition import build_acquisition_manifest
from alphaforge.data.query import Query
from alphaforge.data.types import AcquisitionMetadata, FetchResult
from alphaforge.store.replay import DatasetReplayStore, PITReplayBounds, ReplayError

OBS = pd.Timestamp("2025-01-01", tz="UTC")
RELEASE = pd.Timestamp("2025-01-04 12:00", tz="UTC")
SCOPE = PITReplayBounds(("series",), OBS, OBS, pd.Timestamp("2025-01-10", tz="UTC"))


def _acquired(value=100.0, release=RELEASE):
    frame = pd.DataFrame({
        "series_key": ["series"], "obs_date": [OBS], "asof_utc": [release],
        "value": [value], "revision_id": [release.isoformat()],
    })
    manifest = build_acquisition_manifest(
        frame, source="fixture", query=Query(table="revisions", columns=["value"]),
        configuration="fixture-v1", acquired_at=pd.Timestamp("2025-01-12", tz="UTC"),
        payload_sha256="a" * 64, payload_kind="normalized_parquet", parser_version="fixture-v1",
        result_kind="revisions", retention="none", availability_basis="release",
        availability_precision="timestamp",
    )
    return FetchResult(
        frame, "fixture", "revisions", True, None, result_kind="revisions",
        availability_precision="timestamp", availability_basis="release",
        acquisitions=(AcquisitionMetadata(manifest=manifest),),
    )


def _baseline(tmp_path, initial=None):
    archive = DatasetReplayStore(tmp_path / "archive")
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        if initial is not None:
            ingest_fetch_result(pit, initial)
        pin = archive.capture_pit(pit, SCOPE)
    history = PITRecordedHistory(tmp_path / "history.duckdb")
    return history, history.adopt(archive, pin)


def _request(cutoff=RELEASE):
    return PITSelectionRequest(
        request_id="cell", series=SnapshotSeriesSpec("series"), cutoff=PITCutoff(cutoff),
        observation_bounds=PITObservationBounds(OBS, OBS),
    )


def test_versions_preserve_same_release_and_retry_cannot_replace_correction(tmp_path):
    original_result = _acquired()
    history, baseline = _baseline(tmp_path, original_result)
    correction = _acquired(105.0)
    corrected = history.apply(correction, previous_version=baseline.version_id)
    later = history.apply(
        _acquired(110.0, pd.Timestamp("2025-01-06", tz="UTC")), previous_version=corrected.version_id,
    )
    assert history.apply(correction, previous_version=baseline.version_id) == corrected
    assert history.list_versions() == (baseline, corrected, later)
    assert history.list_versions(start_sequence=1, end_sequence=1) == (corrected,)
    assert [version.sequence for version in (baseline, corrected, later)] == [0, 1, 2]
    assert baseline.lineage_id == later.lineage_id

    reader = PITRecordedHistory(tmp_path / "history.duckdb")
    old, current = [reader.select_slices(version.version_id, [_request()]) for version in (baseline, later)]
    assert old.recorded_version == baseline and current.recorded_version == later
    assert old.rows["value"].tolist() == [100.0] and current.rows["value"].tolist() == [105.0]
    for field in ("source_obs_date", "source_asof_utc", "revision_id", "source"):
        assert old.rows[field].tolist() == current.rows[field].tolist()
    assert old.rows["meta_json"].iloc[0] != current.rows["meta_json"].iloc[0]
    assert correction.acquisitions[0].manifest.acquisition_id in current.rows["meta_json"].iloc[0]
    with pytest.raises(ReplayError, match="scope"):
        reader.select_slices(later.version_id, [_request(pd.Timestamp("2025-01-11", tz="UTC"))])


def test_failed_and_uncommitted_application_never_publish(tmp_path, monkeypatch):
    history, baseline = _baseline(tmp_path, _acquired())
    correction = _acquired(105.0)
    publish = history._publish

    def publish_then_fail(conn, *args):
        candidate = publish(conn, *args)
        reader = PITRecordedHistory(tmp_path / "history.duckdb")
        assert reader.list_versions() == (baseline,)
        with pytest.raises(ReplayError, match="unavailable"):
            reader.select_slices(candidate.version_id, [_request()])
        raise RuntimeError("interrupt after insert")

    with monkeypatch.context() as patch:
        patch.setattr(history, "_publish", publish_then_fail)
        with pytest.raises(RuntimeError, match="interrupt"):
            history.apply(correction, previous_version=baseline.version_id)
    assert history.list_versions() == (baseline,)
    corrected = history.apply(correction, previous_version=baseline.version_id)
    assert corrected.sequence == 1
    with pytest.raises(ReplayError, match="advance"):
        history.apply(_acquired(90), previous_version=baseline.version_id)
    changed = replace(correction, data=correction.data.assign(value=99.0))
    with pytest.raises(ReplayError, match="conflict"):
        history.apply(changed, previous_version=baseline.version_id)


def test_release_collisions_and_corrupted_or_unavailable_versions_fail(tmp_path):
    history, baseline = _baseline(tmp_path, _acquired())
    correction = _acquired(105.0)
    collision = replace(correction, data=correction.data.assign(revision_id="distinct-provider-event"))
    with pytest.raises(PITContractError, match="logical release"):
        history.apply(collision, previous_version=baseline.version_id)
    other, other_base = _baseline(tmp_path / "other", _acquired())
    assert history.list_versions() == (baseline,)
    assert other.list_versions() == (other_base,)
    with pytest.raises(ReplayError, match="unavailable"):
        history.select_slices(other_base.version_id, [_request()])
    corrected = history.apply(correction, previous_version=baseline.version_id)
    with duckdb.connect(str(tmp_path / "history.duckdb")) as conn:
        conn.execute("UPDATE pit_recorded_versions SET rows = ? WHERE sequence = 1", [b"corruption"])
    with pytest.raises(ReplayError, match="digest"):
        history.select_slices(corrected.version_id, [_request()])


def test_adopts_known_legacy_state_and_requires_release_evidence(tmp_path):
    archive = DatasetReplayStore(tmp_path / "archive")
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        pit.upsert_pit_observations(_acquired().data)
        pin = archive.capture_pit(pit, SCOPE)
    history = PITRecordedHistory(tmp_path / "history.duckdb")
    baseline = history.adopt(archive, pin)
    assert history.select_slices(baseline.version_id, [_request()]).rows["value"].tolist() == [100.0]
    assert history.adopt(archive, pin) == baseline
    with pytest.raises(PITContractError, match="logical release"):
        history.apply(_acquired(105.0), previous_version=baseline.version_id)
    no_receipt = replace(_acquired(105.0), acquisitions=())
    with pytest.raises(PITContractError, match="acquisition"):
        history.apply(no_receipt, previous_version=baseline.version_id)
    assert history.list_versions() == (baseline,)
