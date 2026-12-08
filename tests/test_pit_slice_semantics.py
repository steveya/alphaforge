from datetime import date

import duckdb
import pandas as pd
import pytest

from alphaforge.pit import (
    FrozenResolver,
    PITAccessor,
    PITContractError,
    PITTapeSpec,
    SnapshotSeriesSpec,
    TargetPolicy,
    build_snapshot_tape,
    resolve_target_from_releases,
)
from alphaforge.pit._selection import PITCutoff
from alphaforge.pit.exceptions import PITValidationWarning
from alphaforge.pit.models import normalize_release_selection_policy

NS = pd.Timedelta(nanoseconds=1)
US = pd.Timedelta(microseconds=1)


def _persist_events(pit, observations):
    events = pd.DataFrame(
        observations, columns=["obs_date", "asof_utc", "value", "revision_id"],
    ).assign(series_key="demo")
    with pytest.warns(PITValidationWarning, match="null_required_rows"):
        pit.upsert_pit_observations(events, strict="warn")
    return events


def _selected_cells(frame, observation_column):
    return [
        (obs, release, None if pd.isna(value) else value)
        for obs, release, value in frame[
            [observation_column, "source_asof_utc", "value"]
        ].itertuples(index=False, name=None)
    ]


def _golden_cells(events, cutoff, policy):
    expected = []
    for obs in sorted(events["obs_date"].unique()):
        eligible = sorted(
            (row.asof_utc, row.value)
            for row in events.itertuples(index=False)
            if row.obs_date == obs and row.asof_utc <= cutoff
        )
        if policy == "first":
            selected = eligible[:1]
        elif policy == "latest":
            selected = eligible[-1:]
        elif policy["mode"] == "rank":
            rank = policy["rank"]
            selected = eligible[rank - 1:rank]
        else:
            maturity = obs + pd.Timedelta(policy["horizon"])
            selected = [(release, value) for release, value in eligible if release <= maturity][-1:]
        expected.extend((obs, release, None if pd.isna(value) else value) for release, value in selected)
    return expected


@pytest.mark.parametrize(
    ("freq", "end_obs", "align"),
    [("M", "2025-02-01", "month_end"), ("Q", "2025-04-01", "quarter_end")],
)
def test_panel_and_tape_follow_the_same_anchor_and_release_rules(freq, end_obs, align):
    jan = pd.Timestamp("2025-01-01", tz="UTC")
    newer = pd.Timestamp(end_obs, tz="UTC")
    early, revision, late = (jan + pd.Timedelta(days=days) for days in (3, 9, 12))
    newest = newer + pd.Timedelta(days=3)
    cutoffs = (revision - NS, revision, newest + NS)
    policies = {
        "first": "first",
        "latest": "latest",
        "rank": {"mode": "rank", "rank": 3},
        "horizon": {"mode": "horizon", "horizon": "10D"},
    }
    specs = tuple(
        SnapshotSeriesSpec(
            "demo", alias=alias, start_ref="2025-01-01", end_ref=end_obs,
            freq=freq, obs_date_anchor="start", release_policy=policy,
        )
        for alias, policy in policies.items()
    )
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        events = _persist_events(pit, [
            (jan, late, 3.0, "third"), (newer, newest, 4.0, "newer"),
            (jan, early, None, "first"), (jan, revision, 2.0, "second"),
        ])
        tape = build_snapshot_tape(pit, PITTapeSpec(specs, cutoffs))
        for cutoff in cutoffs:
            panel = pit.build_snapshot_panel_long(specs, cutoff, align=align)
            tape_step = tape[tape["step_asof_utc"] == cutoff]
            for alias, policy in policies.items():
                expected = _golden_cells(events, cutoff, policy)
                assert _selected_cells(panel[panel["series_alias"] == alias], "source_obs_date") == expected
                assert _selected_cells(tape_step[tape_step["series_alias"] == alias], "obs_date") == expected


@pytest.mark.parametrize("base", ["1969-12-31T23:59:59.999999Z", "2025-01-04T12:00:00Z"])
def test_selection_cutoff_applies_exact_and_off_grid_bounds(base):
    release = pd.Timestamp(base)
    obs = (release - pd.Timedelta(days=1)).floor("D")
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        _persist_events(pit, [(obs, release, None, "at"), (obs, release + US, 2.0, "after")])
        for boundary, at, expected in (
            ("inclusive", release - NS, None), ("inclusive", release, "at"),
            ("inclusive", release + NS, "at"), ("exclusive", release - NS, None),
            ("exclusive", release, None), ("exclusive", release + NS, "at"),
            ("exclusive", release + US, "at"), ("inclusive", release + US, "after"),
        ):
            cutoff = PITCutoff(at.tz_convert("America/New_York"), boundary)
            assert cutoff.at == at and str(cutoff.at.tz) == "UTC"
            got = pit._select_snapshot_rows("demo", cutoff, bounds=(obs, obs), policy=("latest", None))
            assert got.rows["revision_id"].tolist() == ([] if expected is None else [expected])
            assert got.outcome == ("no_match" if expected is None else "matched")
        for bounds in ((obs + NS, obs + US), (obs - US, obs - NS)):
            got = pit._select_snapshot_rows(
                "demo", PITCutoff(release), bounds=bounds, policy=("latest", None),
            )
            assert got.rows.empty


def test_invalid_new_cutoffs_fail_before_querying():
    for value in (pd.NaT, pd.Timestamp("2025-01-01")):
        with pytest.raises(PITContractError, match="timezone-aware"):
            PITCutoff(value)
    with pytest.raises(PITContractError, match="boundary"):
        PITCutoff(pd.Timestamp("2025-01-01", tz="UTC"), "other")


def test_off_grid_bound_at_pandas_nanosecond_limit():
    instant = pd.Timestamp.max.tz_localize("UTC")
    stored = pd.Timestamp(instant.to_pydatetime(warn=False))
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        _persist_events(pit, [(stored, stored, None, "floor")])
        cutoff = PITCutoff(instant, "exclusive")
        matched = pit._select_snapshot_rows("demo", cutoff, bounds=(stored, stored), policy=("latest", None))
        assert matched.rows["revision_id"].tolist() == ["floor"]
        empty = pit._select_snapshot_rows("demo", cutoff, bounds=(instant, instant), policy=("latest", None))
        assert empty.outcome == "no_match" and empty.rows.empty


@pytest.mark.parametrize(
    "policy", ["latest", "first", {"mode": "rank", "rank": 1}, {"mode": "horizon", "horizon": "3D"}],
)
def test_legacy_panel_and_tape_keep_missing_cutoffs_empty(policy):
    obs = pd.Timestamp("2025-01-01", tz="UTC")
    release = pd.Timestamp("2025-01-02", tz="UTC")
    spec = SnapshotSeriesSpec("demo", release_policy=policy)
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        pit.upsert_pit_observations(pd.DataFrame({
            "series_key": ["demo"], "obs_date": [obs], "asof_utc": [release], "value": [1.0],
        }))
        for missing_cutoff in (pd.NaT, None, "NaT"):
            assert pit.build_snapshot_panel_long([spec], missing_cutoff).empty
        tape = build_snapshot_tape(pit, PITTapeSpec((spec,), (release, pd.NaT)))
        assert tape["step_asof_utc"].tolist() == [release]
        assert _selected_cells(tape, "obs_date") == [(obs, release, 1.0)]


def test_newest_observation_is_chosen_before_applying_release_rank():
    older, newer = pd.to_datetime(["2025-01-01", "2025-02-01"], utc=True)
    release = pd.Timestamp("2025-02-02", tz="UTC")
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        _persist_events(pit, [
            (older, release - 3 * US, 1.0, "first"), (older, release - 2 * US, None, "second"),
            (older, release - US, 3.0, "third"), (newer, release, None, "newer"),
        ])
        cutoff = PITCutoff(release)
        rank = normalize_release_selection_policy({"mode": "rank", "rank": 3})
        newest = pit._select_snapshot_rows(
            "demo", cutoff, bounds=(older, newer), policy=rank, observations="latest_observation",
        )
        assert newest.outcome == "rank_unavailable" and newest.candidate_observation == newer
        assert newest.rows.empty
        before_newest = pit._select_snapshot_rows(
            "demo", PITCutoff(release, "exclusive"), bounds=(older, newer),
            policy=rank, observations="latest_observation",
        )
        assert before_newest.candidate_observation == older
        assert before_newest.rows["revision_id"].tolist() == ["third"]
        exact = pit._select_snapshot_rows("demo", cutoff, bounds=(newer, newer), policy=rank)
        assert exact.outcome == "rank_unavailable" and exact.candidate_observation is None
        all_periods = pit._select_snapshot_rows("demo", cutoff, bounds=(older, newer), policy=rank)
        assert all_periods.rows["revision_id"].tolist() == ["third"]
        latest = pit._select_snapshot_rows(
            "demo", cutoff, bounds=(older, newer), policy=("latest", None),
            observations="latest_observation",
        )
        assert latest.outcome == "matched" and latest.candidate_observation == newer
        assert latest.rows["revision_id"].tolist() == ["newer"] and latest.rows["value"].isna().all()


def test_legacy_frozen_and_target_rules_remain_distinct_from_recorded_rank():
    obs = date(2025, 1, 1)
    clocks = [date(2025, 2, day) for day in (1, 2, 3)]
    frozen = FrozenResolver({("demo", obs): clocks}, n_releases=3)
    assert frozen.resolve("demo", obs, clocks[1], True) == clocks[1]
    events = pd.DataFrame({"obs_date": obs, "asof_utc": clocks, "value": [None, 2.0, 3.0]})
    value, lineage = resolve_target_from_releases(events, TargetPolicy(mode="nth_release", nth=2))
    assert value == 3.0 and lineage["selected_release_row_rank"] == 3
