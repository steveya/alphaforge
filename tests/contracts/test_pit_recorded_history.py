from contextlib import contextmanager
from dataclasses import replace
from shutil import copyfile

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
from alphaforge.store import recorded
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


def _probe_at(history, monkeypatch, start, end):
    times = iter((start.value, end.value))
    monkeypatch.setattr(recorded, "time_ns", lambda: next(times))
    return history.observe_visibility()


def test_wall_clock_requires_reader_brackets_and_replays_from_a_copy(tmp_path, monkeypatch):
    history, baseline = _baseline(tmp_path, _acquired())
    tick = pd.Timedelta(nanoseconds=1)
    clock = pd.Timestamp("2025-01-12 12:00", tz="UTC")
    first = _probe_at(history, monkeypatch, clock, clock + tick)
    assert history.resolve_visibility(first.finished_at) is None
    second = _probe_at(history, monkeypatch, clock + 5 * tick, clock + 6 * tick)

    corrected = history.apply(_acquired(105.0), previous_version=baseline.version_id)
    third = _probe_at(history, monkeypatch, clock + 10 * tick, clock + 11 * tick)
    fourth = _probe_at(history, monkeypatch, clock + 20 * tick, clock + 21 * tick)
    copy = tmp_path / "wall-clock-copy.duckdb"
    copyfile(tmp_path / "history.duckdb", copy)
    reader = PITRecordedHistory(copy)
    for cutoff in (clock + tick, clock + 3 * tick, clock + 5 * tick):
        visible = reader.resolve_visibility(cutoff)
        assert visible.version == baseline
        assert (visible.before, visible.after) == (first, second)
        assert reader.select_slices(visible.version.version_id, [_request()]).rows["value"].tolist() == [100.0]
    visible = reader.resolve_visibility(clock + 11 * tick)
    assert visible.version == corrected
    assert (visible.before, visible.after) == (third, fourth)
    assert reader.select_slices(visible.version.version_id, [_request()]).rows["value"].tolist() == [105.0]
    for cutoff in (clock, clock + 6 * tick, clock + 9 * tick, clock + 10 * tick, clock + 21 * tick):
        assert reader.resolve_visibility(cutoff) is None
    with pytest.raises(ReplayError, match="timezone"):
        reader.resolve_visibility(clock.tz_localize(None))


def test_uncommitted_application_and_retry_do_not_supply_visibility(tmp_path, monkeypatch):
    history, baseline = _baseline(tmp_path, _acquired())
    correction = _acquired(105.0)
    clock = pd.Timestamp("2025-01-12 12:00", tz="UTC")
    step = pd.Timedelta(seconds=1)
    assert history.resolve_visibility(clock) is None
    publish = history._publish

    def interrupt(conn, *args):
        candidate = publish(conn, *args)
        probe = _probe_at(history, monkeypatch, clock, clock + step)
        assert probe.version == baseline
        with pytest.raises(ReplayError, match="unavailable"):
            history.select_slices(candidate.version_id, [_request()])
        raise RuntimeError("interrupted write")

    with monkeypatch.context() as patch:
        patch.setattr(history, "_publish", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            history.apply(correction, previous_version=baseline.version_id)
    second = _probe_at(history, monkeypatch, clock + 5 * step, clock + 6 * step)
    assert history.resolve_visibility(clock + 3 * step).version == baseline
    assert second.version == baseline
    corrected = history.apply(correction, previous_version=baseline.version_id)
    assert history.apply(correction, previous_version=baseline.version_id) == corrected
    assert history.resolve_visibility(clock + 8 * step) is None


def test_reader_sessions_and_clock_regression_leave_unverified_intervals(tmp_path, monkeypatch):
    history, baseline = _baseline(tmp_path)
    restarted = PITRecordedHistory(tmp_path / "history.duckdb")
    clock = pd.Timestamp("2025-01-12 12:00", tz="UTC")
    step = pd.Timedelta(seconds=1)
    _probe_at(history, monkeypatch, clock, clock + step)
    _probe_at(restarted, monkeypatch, clock + 10 * step, clock + 11 * step)
    assert history.resolve_visibility(clock + 5 * step) is None

    _probe_at(history, monkeypatch, clock + 20 * step, clock + 21 * step)
    assert history.resolve_visibility(clock + 15 * step).version == baseline

    def reject_probe(*args, **kwargs):
        pytest.fail("a backward start must be detected before opening the probe snapshot")

    with monkeypatch.context() as patch:
        patch.setattr(recorded, "_verified_history", reject_probe)
        with pytest.raises(ReplayError, match="clock"):
            _probe_at(history, patch, clock + 18 * step, clock + 19 * step)
    assert restarted.resolve_visibility(clock + 15 * step) is None
    _probe_at(restarted, monkeypatch, clock + 22 * step, clock + 23 * step)
    for cutoff in (18, 19, 21):
        assert restarted.resolve_visibility(clock + cutoff * step) is None
    next_probe = _probe_at(history, monkeypatch, clock + 24 * step, clock + 25 * step)
    assert next_probe.version == baseline
    assert history.resolve_visibility(clock + 23 * step) is None
    _probe_at(history, monkeypatch, clock + 28 * step, clock + 29 * step)
    assert restarted.resolve_visibility(clock + 27 * step).version == baseline


@pytest.mark.parametrize("regressed", [8, 14])
def test_clock_fault_covers_the_high_water_from_another_recorder(tmp_path, monkeypatch, regressed):
    history, baseline = _baseline(tmp_path, _acquired())
    other = PITRecordedHistory(tmp_path / "history.duckdb")
    clock = pd.Timestamp("2025-01-12 12:00", tz="UTC")
    step = pd.Timedelta(seconds=1)
    _probe_at(history, monkeypatch, clock, clock + step)
    _probe_at(history, monkeypatch, clock + 10 * step, clock + 11 * step)
    _probe_at(other, monkeypatch, clock + 15 * step, clock + 16 * step)
    _probe_at(other, monkeypatch, clock + 20 * step, clock + 21 * step)
    corrected = history.apply(_acquired(105.0), previous_version=baseline.version_id)
    assert other.resolve_visibility(clock + 18 * step).version == baseline
    with pytest.raises(ReplayError, match="clock"):
        _probe_at(history, monkeypatch, clock + regressed * step, clock + (regressed + 1) * step)
    clean = PITRecordedHistory(tmp_path / "history.duckdb")
    assert clean.resolve_visibility(clock + 18 * step) is None
    _probe_at(history, monkeypatch, clock + 22 * step, clock + 23 * step)
    _probe_at(history, monkeypatch, clock + 26 * step, clock + 27 * step)
    assert clean.resolve_visibility(clock + 25 * step).version == corrected


def test_first_probe_can_publish_a_clock_fault(tmp_path, monkeypatch):
    history, baseline = _baseline(tmp_path)
    clock = pd.Timestamp("2025-01-12 12:00", tz="UTC")
    step = pd.Timedelta(seconds=1)
    with pytest.raises(ReplayError, match="clock"):
        _probe_at(history, monkeypatch, clock + step, clock)
    _probe_at(history, monkeypatch, clock + 2 * step, clock + 3 * step)
    _probe_at(history, monkeypatch, clock + 5 * step, clock + 6 * step)
    assert history.resolve_visibility(clock + step) is None
    assert history.resolve_visibility(clock + 4 * step).version == baseline


def test_clock_fault_alone_retains_the_high_water_after_reopening(tmp_path, monkeypatch):
    history, _ = _baseline(tmp_path)
    clock = pd.Timestamp("2025-01-12 12:00", tz="UTC")
    step = pd.Timedelta(seconds=1)
    with pytest.raises(ReplayError, match="clock"):
        _probe_at(history, monkeypatch, clock + 30 * step, clock + 10 * step)
    restarted = PITRecordedHistory(tmp_path / "history.duckdb")
    with pytest.raises(ReplayError, match="clock"):
        _probe_at(restarted, monkeypatch, clock + 6 * step, clock + 7 * step)
    with pytest.raises(ReplayError, match="clock"):
        _probe_at(restarted, monkeypatch, clock + 9 * step, clock + 10 * step)
    assert restarted.resolve_visibility(clock + 8 * step) is None


def test_writer_can_commit_between_probe_and_receipt_publication(tmp_path, monkeypatch):
    history, baseline = _baseline(tmp_path, _acquired())
    writer = PITRecordedHistory(tmp_path / "history.duckdb")
    clock = pd.Timestamp("2025-01-12 12:00", tz="UTC")
    step = pd.Timedelta(seconds=1)
    _probe_at(history, monkeypatch, clock, clock + step)
    accepted = []

    def finish_after_commit():
        yield (clock + 4 * step).value
        accepted.append(writer.apply(_acquired(105.0), previous_version=baseline.version_id))
        yield (clock + 5 * step).value

    samples = finish_after_commit()
    monkeypatch.setattr(recorded, "time_ns", lambda: next(samples))
    observed = history.observe_visibility()
    assert observed.version == baseline
    assert history.resolve_visibility(clock + 4 * step).version == baseline
    _probe_at(history, monkeypatch, clock + 6 * step, clock + 7 * step)
    _probe_at(history, monkeypatch, clock + 9 * step, clock + 10 * step)
    assert history.resolve_visibility(clock + 5 * step) is None
    assert history.resolve_visibility(clock + 9 * step).version == accepted[0]


@pytest.mark.parametrize("failure", ["rollback", "lost_acknowledgment"])
def test_clock_fault_persists_on_retry_after_interrupted_publication(tmp_path, monkeypatch, failure):
    history, _ = _baseline(tmp_path)
    clock = pd.Timestamp("2025-01-12 12:00", tz="UTC")
    step = pd.Timedelta(seconds=1)
    _probe_at(history, monkeypatch, clock, clock + step)
    _probe_at(history, monkeypatch, clock + 10 * step, clock + 11 * step)
    publish = recorded.publish_clock_fault
    transaction = recorded._pit_write_transaction

    def interrupt(conn, *args):
        publish(conn, *args)
        raise RuntimeError("interrupted clock-fault publication")

    @contextmanager
    def lose_acknowledgment(conn):
        with transaction(conn):
            yield
        raise RuntimeError("interrupted clock-fault publication")

    with monkeypatch.context() as patch:
        if failure == "rollback":
            patch.setattr(recorded, "publish_clock_fault", interrupt)
        else:
            patch.setattr(recorded, "_pit_write_transaction", lose_acknowledgment)
        with pytest.raises(RuntimeError, match="clock-fault publication"):
            _probe_at(history, patch, clock + 8 * step, clock + 9 * step)
    with pytest.raises(ReplayError, match="fault must be recorded"):
        history.resolve_visibility(clock + 5 * step)
    _probe_at(history, monkeypatch, clock + 20 * step, clock + 21 * step)
    assert PITRecordedHistory(tmp_path / "history.duckdb").resolve_visibility(clock + 5 * step) is None


def test_visibility_receipt_rollback_and_corruption_fail_closed(tmp_path, monkeypatch):
    history, baseline = _baseline(tmp_path)
    clock = pd.Timestamp("2025-01-12 12:00", tz="UTC")
    step = pd.Timedelta(seconds=1)
    first = _probe_at(history, monkeypatch, clock, clock + step)
    publish = recorded.publish_observation

    def interrupt(conn, *args):
        publish(conn, *args)
        assert PITRecordedHistory(tmp_path / "history.duckdb").resolve_visibility(first.finished_at) is None
        raise RuntimeError("interrupted observation")

    with monkeypatch.context() as patch:
        patch.setattr(recorded, "publish_observation", interrupt)
        with pytest.raises(RuntimeError, match="interrupted observation"):
            _probe_at(history, patch, clock + 4 * step, clock + 5 * step)
    assert history.resolve_visibility(first.finished_at) is None
    right = _probe_at(history, monkeypatch, clock + 6 * step, clock + 7 * step)
    assert history.resolve_visibility(first.finished_at).after == right

    with duckdb.connect(str(tmp_path / "history.duckdb")) as conn:
        conn.execute(
            "UPDATE pit_visibility_observations SET manifest = ? WHERE receipt_id = ?",
            [b"corruption", right.receipt_id],
        )
    with pytest.raises(ReplayError, match="receipt.*digest"):
        history.resolve_visibility(first.finished_at)
    assert history.select_slices(baseline.version_id, [_request()]).recorded_version == baseline


def test_versions_preserve_same_release_and_retry_cannot_replace_correction(tmp_path):
    original_result = _acquired()
    history, baseline = _baseline(tmp_path, original_result)
    correction = _acquired(105.0)
    corrected = history.apply(correction, previous_version=baseline.version_id)
    later = history.apply(
        _acquired(110.0, pd.Timestamp("2025-01-06", tz="UTC")), previous_version=corrected.version_id,
    )
    assert history.apply(correction, previous_version=baseline.version_id) == corrected
    with pytest.raises(ReplayError, match="adopted baseline"):
        history.apply(original_result, previous_version=later.version_id)
    assert history.list_versions() == (baseline, corrected, later)
    assert history.list_versions(start_sequence=1, end_sequence=1) == (corrected,)
    assert [version.sequence for version in (baseline, corrected, later)] == [0, 1, 2]
    assert baseline.lineage_id == later.lineage_id

    offline = tmp_path / "offline-copy.duckdb"
    copyfile(tmp_path / "history.duckdb", offline)
    reader = PITRecordedHistory(offline)
    old, current = [reader.select_slices(version.version_id, [_request()]) for version in (baseline, later)]
    assert old.recorded_version == baseline and current.recorded_version == later
    assert old.pit_pin is None and current.pit_pin is None
    assert current.requests["coverage"].tolist() == ["recorded_scope"]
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


@pytest.mark.parametrize("ambiguous", ["release_clock", "acquisition_config"])
def test_legacy_release_ambiguity_cannot_be_overwritten(tmp_path, ambiguous):
    initial = _acquired()
    if ambiguous == "release_clock":
        initial = replace(initial, data=initial.data.assign(release_time_utc=RELEASE - pd.Timedelta(hours=1)))
    else:
        first = initial.acquisitions[0]
        other = replace(first, manifest=replace(first.manifest, configured_source_id="other"))
        initial = replace(initial, acquisitions=(first, other))
    history, baseline = _baseline(tmp_path, initial)
    with pytest.raises(PITContractError, match="logical release"):
        history.apply(_acquired(105.0), previous_version=baseline.version_id)
    assert history.list_versions() == (baseline,)


def test_acquisition_slices_are_disjoint_and_cannot_revert_an_accepted_correction(tmp_path):
    history, baseline = _baseline(tmp_path)
    bulk = _acquired()
    record = bulk.acquisitions[0]
    receipt = replace(record.manifest, row_count=3)
    later = _acquired(120.0, pd.Timestamp("2025-01-06", tz="UTC")).data
    bulk = replace(
        bulk, data=pd.concat([bulk.data, later], ignore_index=True),
        acquisitions=(replace(record, manifest=receipt),),
    )
    original = history.apply(bulk, previous_version=baseline.version_id)
    correction = history.apply(_acquired(105.0), previous_version=original.version_id)
    with pytest.raises(ReplayError, match="overlapping"):
        history.apply(replace(bulk, data=bulk.data.iloc[:1]), previous_version=correction.version_id)
    disjoint = replace(bulk, data=_acquired(90.0, pd.Timestamp("2025-01-03", tz="UTC")).data)
    forged = replace(disjoint, acquisitions=(replace(record, manifest=replace(receipt, payload_sha256="c" * 64)),))
    with pytest.raises(ReplayError, match="accepted receipt"):
        history.apply(forged, previous_version=correction.version_id)
    filled = history.apply(disjoint, previous_version=correction.version_id)
    assert history.select_slices(filled.version_id, [_request()]).rows["value"].tolist() == [105.0]
    assert history.select_slices(filled.version_id, [_request(RELEASE - pd.Timedelta(seconds=1))]).rows[
        "value"
    ].tolist() == [90.0]
    assert history.apply(bulk, previous_version=baseline.version_id) == original


def test_read_and_list_fail_if_another_lineage_is_spliced_in(tmp_path):
    history, baseline = _baseline(tmp_path)
    other, other_base = _baseline(tmp_path / "other")
    foreign = other.apply(_acquired(), previous_version=other_base.version_id)
    with duckdb.connect(str(tmp_path / "other" / "history.duckdb")) as conn:
        [row] = conn.execute("SELECT * FROM pit_recorded_versions WHERE version_id = ?", [foreign.version_id]).fetchall()
    with duckdb.connect(str(tmp_path / "history.duckdb")) as conn:
        conn.execute("INSERT INTO pit_recorded_versions VALUES (?, ?, ?, ?)", row)
    with pytest.raises(ReplayError, match="lineage"):
        history.select_slices(foreign.version_id, [_request()])
    with pytest.raises(ReplayError, match="lineage"):
        history.list_versions()
    assert history.select_slices(baseline.version_id, [_request()]).requests["outcome"].tolist() == ["no_match"]


def test_unavailable_predecessor_fails_explicitly(tmp_path):
    history, baseline = _baseline(tmp_path)
    first = history.apply(_acquired(), previous_version=baseline.version_id)
    correction = history.apply(_acquired(105.0), previous_version=first.version_id)
    with duckdb.connect(str(tmp_path / "history.duckdb")) as conn:
        conn.execute("DELETE FROM pit_recorded_versions WHERE version_id = ?", [first.version_id])
    with pytest.raises(ReplayError, match="unavailable"):
        history.select_slices(first.version_id, [_request()])
    with pytest.raises(ReplayError, match="predecessor"):
        history.select_slices(correction.version_id, [_request()])
    with pytest.raises(ReplayError, match="predecessor"):
        history.list_versions(start_sequence=2)


def test_same_lineage_tail_must_link_all_the_way_to_baseline(tmp_path):
    history, baseline = _baseline(tmp_path)
    fork_path = tmp_path / "fork.duckdb"
    copyfile(tmp_path / "history.duckdb", fork_path)
    fork = PITRecordedHistory(fork_path)
    history.apply(_acquired(99.0), previous_version=baseline.version_id)
    fork_base = fork.apply(_acquired(), previous_version=baseline.version_id)
    fork_next = fork.apply(_acquired(101.0), previous_version=fork_base.version_id)
    fork_tip = fork.apply(_acquired(102.0), previous_version=fork_next.version_id)
    with duckdb.connect(str(fork_path)) as conn:
        tail = conn.execute("SELECT * FROM pit_recorded_versions WHERE sequence >= 2").fetchall()
    with duckdb.connect(str(tmp_path / "history.duckdb")) as conn:
        conn.executemany("INSERT INTO pit_recorded_versions VALUES (?, ?, ?, ?)", tail)

    with pytest.raises(ReplayError, match="predecessor"):
        history.select_slices(fork_tip.version_id, [_request()])
    with pytest.raises(ReplayError, match="predecessor"):
        history.list_versions(start_sequence=3)
    with pytest.raises(ReplayError, match="predecessor"):
        history.apply(_acquired(103.0), previous_version=fork_tip.version_id)
