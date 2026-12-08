from dataclasses import replace

import duckdb
import pandas as pd
import pytest

from alphaforge import (
    PITAccessor,
    PITContractError,
    PITCutoff,
    PITObservationBounds,
    PITSelectionRequest,
    SnapshotSeriesSpec,
    maturity_requests,
    observation_history_requests,
    snapshot_requests,
)
from alphaforge.pit.exceptions import PITValidationWarning
from alphaforge.store.replay import DatasetReplayStore, PITReplayBounds
from alphaforge.time.ref_period import RefPeriod


def _utc(value):
    return pd.Timestamp(value, tz="UTC")


def test_jagged_snapshot_history_and_maturity_agree_on_pinned_cells(tmp_path):
    months = tuple(RefPeriod.parse(period) for period in ("2025-03", "2025-04", "2025-05"))
    observations = tuple(month.obs_date() for month in months)
    cutoffs = tuple(PITCutoff(_utc(day)) for day in ("2025-04-10", "2025-05-10", "2025-06-10"))
    series = SnapshotSeriesSpec("monthly", freq="M")
    vertical = snapshot_requests(replace(series, start_ref=months[0], end_ref=months[-1]), cutoffs)
    horizontal = observation_history_requests(series, months[0], (*cutoffs, cutoffs[0]))
    diagonal = maturity_requests(
        series, tuple(zip(months, observations, strict=True)), [pd.Timedelta(days=10)],
    )
    assert horizontal == observation_history_requests(series, months[0], (*cutoffs, cutoffs[0]))
    assert len({request.request_id for request in horizontal}) == 4
    frame = pd.DataFrame({
        "series_key": "monthly",
        "obs_date": [observations[0]] * 3 + [observations[1]] * 2 + [observations[2]],
        "asof_utc": [_utc(day) for day in (
            "2025-04-04", "2025-04-09", "2025-05-03", "2025-05-10", "2025-06-05", "2025-06-10",
        )],
        "value": [98.0, 100.0, 102.0, 105.0, 106.0, None],
        "revision_id": ["mar-first", "mar-apr", "mar-may", "apr-may", "apr-jun", "may-jun"],
        "source": "synthetic",
    })
    store = DatasetReplayStore(tmp_path)
    requests = (*vertical, *horizontal, *diagonal)
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        with pytest.warns(PITValidationWarning, match="null_required_rows"):
            pit.upsert_pit_observations(frame, strict="warn")
        pin = store.capture_pit(pit, PITReplayBounds(("monthly",), observations[0], observations[-1], cutoffs[-1].at))
        live = pit.select_slices(requests)
        events = pit.get_revision_path_multi(pd.DataFrame({
            "request_id": ["march-events"], "series_key": ["monthly"], "obs_date": [observations[0]],
        }))
        assert events["revision_id"].tolist() == ["mar-first", "mar-apr", "mar-may"]
        pit.upsert_pit_observations(frame.iloc[[2]].assign(value=102.5))
        assert 102.5 in pit.select_slices(horizontal).rows["value"].tolist()

    frozen = store.select_slices(pin, requests)
    pd.testing.assert_frame_equal(frozen.rows, live.rows)
    assert frozen.pit_pin == pin
    assert frozen.requests["request_id"].tolist() == [request.request_id for request in requests]
    cells = frozen.rows.set_index(["request_id", "source_obs_date"])
    for index, request in enumerate(diagonal):
        lineage = cells.loc[(request.request_id, observations[index])]
        sample = cells.loc[(vertical[index].request_id, observations[index])]
        pd.testing.assert_series_equal(lineage, sample, check_names=False)
    for index, request in enumerate(horizontal[:3]):
        left = cells.loc[(request.request_id, observations[0])]
        right = cells.loc[(vertical[index].request_id, observations[0])]
        pd.testing.assert_series_equal(left, right, check_names=False)
    diagonal_rows = frozen.rows.loc[frozen.rows["request_id"].isin(r.request_id for r in diagonal)]
    assert diagonal_rows["revision_id"].tolist() == ["mar-apr", "apr-may", "may-jun"]
    assert diagonal_rows["value"].isna().tolist() == [False, False, True]

    feature, label = horizontal[0], diagonal[1]
    fit_cutoff = PITCutoff(_utc("2025-05-05"))
    assert feature.cutoff.at < fit_cutoff.at < label.cutoff.at
    fit_view = observation_history_requests(series, months[0], [fit_cutoff])
    assert store.select_slices(pin, fit_view).rows["revision_id"].tolist() == ["mar-may"]
    assert store.select_slices(pin, [feature, label]).rows["revision_id"].tolist() == ["mar-apr", "apr-may"]

    first = observation_history_requests(replace(series, release_policy="first"), months[0], cutoffs[:1])
    assert store.select_slices(pin, first).rows["revision_id"].tolist() == ["mar-first"]
    before = maturity_requests(
        series, [(months[-1], observations[-1])], [pd.Timedelta(days=10)], boundary="exclusive",
    )
    assert store.select_slices(pin, before).requests["outcome"].tolist() == ["no_match"]


def test_pinned_currency_windows_separate_signal_clock_from_formation(tmp_path):
    series = SnapshotSeriesSpec("score")
    clock = tuple(_utc(date) for date in ("2025-03-07 21:00", "2025-03-10 20:00"))
    formations = tuple(_utc(date) for date in ("2025-03-10 13:30", "2025-03-11 13:30"))
    age = pd.Timedelta(days=3)
    requests = tuple(PITSelectionRequest(
        request_id=f"formation:{index}",
        series=series,
        cutoff=PITCutoff(cutoff, "exclusive"),
        observation_bounds=PITObservationBounds(cutoff - age, cutoff),
        observations="latest_observation",
    ) for index, cutoff in enumerate((clock[0], clock[1], clock[1])))
    assert all(signal < formation for signal, formation in zip(clock, formations, strict=True))

    store = DatasetReplayStore(tmp_path)
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        pit.upsert_pit_observations(pd.DataFrame({
            "series_key": "score",
            "obs_date": [_utc("2025-03-07"), _utc("2025-03-10")],
            "asof_utc": [clock[0] - pd.Timedelta(seconds=1), clock[1]],
            "revision_id": ["known", "at-close"],
            "value": [0.2, 9.0],
        }))
        pin = store.capture_pit(pit, PITReplayBounds(("score",), clock[0] - age, clock[1], clock[1]))
    result = store.select_slices(pin, requests)
    assert result.requests["request_id"].tolist() == ["formation:0", "formation:1", "formation:2"]
    assert result.requests["outcome"].tolist() == ["matched", "no_match", "no_match"]
    assert result.rows["revision_id"].tolist() == ["known"]


def test_quarter_start_reference_and_elapsed_maturity_across_dst():
    period = RefPeriod.parse("2025Q1")
    series = SnapshotSeriesSpec("gdp", alias="real-gdp", freq="Q", obs_date_anchor="start", release_policy="first")
    anchor = pd.Timestamp("2025-03-08 16:00", tz="America/New_York")
    offsets = [pd.Timedelta(days=1)] * 2
    requests = maturity_requests(series, [(period, anchor)], offsets, boundary="exclusive")
    assert [request.cutoff for request in requests] == [PITCutoff(_utc("2025-03-09 21:00"), "exclusive")] * 2
    assert len({request.request_id for request in requests}) == 2
    assert all(request.series == replace(series, start_ref=period, end_ref=period) for request in requests)
    instant = observation_history_requests(series, _utc("2025-01-01 01:02:03.123456789"), [requests[0].cutoff])[0]
    assert instant.observation_bounds.start == instant.observation_bounds.end == _utc("2025-01-01 01:02:03.123456789")
    with duckdb.connect() as conn:
        result = PITAccessor(conn).select_slices(requests)
    assert result.requests["start_obs"].tolist() == [_utc("2025-01-01")] * 2


def test_constructors_validate_bounds_and_maturity_even_without_results():
    series = SnapshotSeriesSpec("series", freq="M")
    period = RefPeriod.parse("2025-03")
    cutoff = PITCutoff(_utc("2025-04-10"))
    bounds = PITObservationBounds(_utc("2025-03-01"), _utc("2025-03-31"))
    assert snapshot_requests(series, [], observation_bounds=bounds) == ()
    with pytest.raises(PITContractError, match="both observation bounds"):
        snapshot_requests(series, [])
    with pytest.raises(PITContractError, match="either instant bounds or reference bounds"):
        snapshot_requests(replace(series, start_ref=period), [cutoff], observation_bounds=bounds)
    with pytest.raises(PITContractError, match="unbounded"):
        observation_history_requests(replace(series, end_ref=period), period, [])
    with pytest.raises(PITContractError, match="frequency"):
        observation_history_requests(series, RefPeriod.parse("2025Q1"), [])
    with pytest.raises(PITContractError, match="timezone-aware"):
        maturity_requests(series, [(period, pd.Timestamp("2025-03-31"))], [pd.Timedelta(0)])
    with pytest.raises(PITContractError, match="duration"):
        maturity_requests(series, [(period, bounds.end)], [pd.NaT])
    with pytest.raises(PITContractError, match="boundary"):
        maturity_requests(series, [], [], boundary="invalid")


def test_elapsed_offsets_keep_exact_cutoffs_outside_nanosecond_range():
    series = SnapshotSeriesSpec("series")
    far = _utc("2500-01-01")
    edge = _utc("2262-04-11 23:47:16.854775001")
    requests = maturity_requests(series, [(edge, edge)], [pd.Timedelta(nanoseconds=999)])
    expected = pd.Timestamp("2262-04-11 23:47:16.854776", tz="UTC")
    assert requests[0].cutoff.at == expected
    requests = maturity_requests(series, [(far, far)], [pd.Timedelta(0), pd.Timedelta(microseconds=1)])
    assert [request.cutoff.at for request in requests] == [far, _utc("2500-01-01 00:00:00.000001")]
    with pytest.raises(PITContractError, match="precision"):
        maturity_requests(series, [(far, far)], [pd.Timedelta(nanoseconds=1)])
