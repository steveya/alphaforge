import duckdb
import pandas as pd
import pytest

from alphaforge import PITAccessor, align_pit_snapshot
from alphaforge.pit.exceptions import PITContractError


def _at(day):
    return pd.Timestamp(f"2025-01-{day:02d}", tz="UTC")


@pytest.mark.parametrize("freshness_clock", ["observation", "release"])
def test_alignment_matches_predecessor_oracle(freshness_clock):
    snapshot = pd.DataFrame({
        "series_key": ["score", "score"], "obs_date": [_at(6), _at(2)],
        "source_asof_utc": [_at(7), _at(3)], "value": [None, 5.0],
        "revision_id": ["withdrawal", "first"],
    })
    targets = pd.DatetimeIndex([_at(day) for day in (9, 1, 5, 4, 6, 4)], name="formation")
    limit = pd.Timedelta(days=2)
    aligned = align_pit_snapshot(
        snapshot, targets, snapshot_asof=_at(10), max_staleness=limit, freshness_clock=freshness_clock,
    )
    assert aligned.index.identical(targets)
    assert aligned["snapshot_asof_utc"].tolist() == [_at(10)] * len(targets)
    for target, actual in zip(targets, aligned.itertuples(index=False), strict=True):
        prior = [row for row in snapshot.itertuples(index=False) if row.obs_date <= target]
        if not prior:
            assert actual.alignment_status == "no_prior"
            assert pd.isna(actual.source_obs_date) and pd.isna(actual.source_asof_utc)
            assert pd.isna(actual.source_value) and pd.isna(actual.value) and not actual.is_stale
            continue

        selected = max(prior, key=lambda row: row.obs_date)
        clock = selected.obs_date if freshness_clock == "observation" else selected.source_asof_utc
        age = target - clock
        assert (actual.source_obs_date, actual.source_asof_utc, actual.revision_id) == (
            selected.obs_date, selected.source_asof_utc, selected.revision_id,
        )
        assert actual.age == age
        assert bool(actual.is_stale) == (age > limit)
        if pd.isna(selected.value):
            assert actual.alignment_status == "missing"
            assert pd.isna(actual.value) and pd.isna(actual.source_value)
        elif age > limit:
            assert actual.alignment_status == "stale" and pd.isna(actual.value)
            assert actual.source_value == selected.value
        else:
            assert actual.alignment_status == "matched" and actual.value == selected.value


def test_currency_score_alignment_uses_each_signal_cutoff():
    frame = pd.DataFrame({
        "series_key": ["score", "score", "score"], "obs_date": [_at(2), _at(2), _at(6)],
        "asof_utc": [_at(3), _at(7), _at(8)], "value": [1.0, 2.0, 3.0],
    })
    limit = pd.Timedelta(days=4)
    with duckdb.connect() as conn:
        pit = PITAccessor(conn)
        pit.upsert_pit_observations(frame)
        retrospective = pit.get_snapshot_multi(["score"], _at(8))
        for day, expected in [(6, 1.0), (7, None), (8, 3.0)]:
            cutoff = _at(day)
            snapshot = pit.get_snapshot_multi(["score"], cutoff)
            aligned = align_pit_snapshot(
                snapshot, pd.DatetimeIndex([cutoff]), snapshot_asof=cutoff, max_staleness=limit,
            ).iloc[0]
            bounded = pit.get_snapshot_multi(["score"], cutoff, start=cutoff - limit, end=cutoff)
            if expected is None:
                assert pd.isna(aligned["value"]) and bounded.empty
                assert aligned["alignment_status"] == "stale"
            else:
                serial = bounded.sort_values("obs_date").iloc[-1]
                assert aligned["value"] == serial["value"] == expected
                assert aligned["source_obs_date"] == serial["obs_date"]
                assert aligned["source_asof_utc"] == serial["source_asof_utc"]

        with pytest.raises(PITContractError, match="snapshot cutoff"):
            align_pit_snapshot(
                retrospective, pd.DatetimeIndex([_at(6)]), snapshot_asof=_at(6), max_staleness=limit,
            )
        later_view = align_pit_snapshot(
            retrospective, pd.DatetimeIndex([_at(5)]), snapshot_asof=_at(8), max_staleness=limit,
        ).iloc[0]
        assert later_view["value"] == 2.0 and later_view["snapshot_asof_utc"] == _at(8)


def test_empty_snapshot_keeps_cutoff_and_no_prior_status():
    rows = pd.DataFrame(columns=["obs_date", "source_asof_utc", "value"])
    aligned = align_pit_snapshot(
        rows, pd.DatetimeIndex([_at(1)]), snapshot_asof=_at(2), max_staleness=pd.Timedelta(0),
    )
    assert aligned["alignment_status"].tolist() == ["no_prior"]
    assert aligned["snapshot_asof_utc"].tolist() == [_at(2)]
    assert aligned["source_obs_date"].isna().all() and aligned["source_asof_utc"].isna().all()


def test_alignment_keeps_large_integer_source_payload_and_identity_exact():
    score = 2**62 + 1
    revision_id = 2**63 + 1
    rows = pd.DataFrame({
        "obs_date": [_at(2)], "source_asof_utc": [_at(2)],
        "value": pd.Series([score], dtype="int64"),
        "revision_id": pd.Series([revision_id], dtype="uint64"),
    })
    aligned = align_pit_snapshot(
        rows, pd.DatetimeIndex([_at(1), _at(2), _at(3)]),
        snapshot_asof=_at(2), max_staleness=pd.Timedelta(0),
    )
    assert aligned["value"].dropna().tolist() == [score]
    assert aligned["source_value"].dropna().tolist() == [score, score]
    assert aligned["revision_id"].dropna().tolist() == [revision_id, revision_id]


def test_alignment_uses_raw_observation_when_display_date_is_present():
    rows = pd.DataFrame({
        "obs_date": [_at(8)], "source_obs_date": [_at(2)],
        "source_asof_utc": [_at(3)], "value": [8.0],
    })
    aligned = align_pit_snapshot(
        rows, pd.DatetimeIndex([_at(4)]), snapshot_asof=_at(10), max_staleness=pd.Timedelta(days=2),
    ).iloc[0]
    assert aligned["value"] == 8.0
    assert aligned["obs_date"] == _at(8) and aligned["source_obs_date"] == _at(2)


def test_alignment_computes_exact_age_beyond_nanosecond_timedelta_range():
    observation = pd.Timestamp("1800-01-01", tz="UTC")
    target = pd.Timestamp("2200-01-01", tz="UTC")
    rows = pd.DataFrame({
        "obs_date": [observation], "source_asof_utc": [observation], "value": [1.0],
    })
    aligned = align_pit_snapshot(
        rows, pd.DatetimeIndex([target]), snapshot_asof=target, max_staleness=pd.Timedelta(days=1),
    ).iloc[0]
    assert aligned["alignment_status"] == "stale"
    assert aligned["age"].days == 146097


def test_release_freshness_never_falls_back_to_an_older_observation():
    rows = pd.DataFrame({
        "obs_date": [_at(2), _at(6)], "source_asof_utc": [_at(8), _at(6)], "value": [2.0, 6.0],
    })
    aligned = align_pit_snapshot(
        rows, pd.DatetimeIndex([_at(9)]), snapshot_asof=_at(9),
        max_staleness=pd.Timedelta(days=2), freshness_clock="release",
    ).iloc[0]
    assert aligned["alignment_status"] == "stale" and pd.isna(aligned["value"])
    assert aligned["source_obs_date"] == _at(6) and aligned["source_value"] == 6.0
