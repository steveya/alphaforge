import pandas as pd
import pytest

from alphaforge.data.context import DataContext
from alphaforge.features.dataset_builder import build_dataset
from alphaforge.features.dataset_spec import (
    DatasetArtifact,
    DatasetSpec,
    FeatureRequest,
    JoinPolicy,
    MissingnessPolicy,
    TargetRequest,
    TimeSpec,
    UniverseSpec,
)
from alphaforge.features.frame import FeatureFrame
from alphaforge.features.target_template import TargetFrame
from alphaforge.features.template import SliceSpec
from alphaforge.time.calendar import TradingCalendar
from alphaforge.time.grids import EventGrid


class TinyTemplate:
    name = "tiny"
    version = "1.0"
    param_space = {}

    def requires(self, params):
        return []

    def transform(self, ctx, params, slice: SliceSpec, state):
        # intentionally create a sparse feature: only first session x first entity
        cal = ctx.calendars["XNYS"]
        sessions = cal.sessions(str(slice.start.date()), str(slice.end.date()))
        times = pd.DatetimeIndex([sessions[0]])
        idx = pd.MultiIndex.from_product(
            [times, [slice.entities[0]]], names=["ts_utc", "entity_id"]
        )
        X = pd.DataFrame({"f": [1.0]}, index=idx)
        catalog = pd.DataFrame([{"feature_id": "f", "family": "tiny"}]).set_index(
            "feature_id"
        )
        return FeatureFrame(X=X, catalog=catalog, meta={})


class DummyTarget:
    name = "dummy"
    version = "1.0"
    param_space = {}

    def transform(self, ctx, params, slice: SliceSpec, state):
        # return a series indexed at session dates only (no entity dim)
        cal = ctx.calendars["XNYS"]
        sessions = cal.sessions(str(slice.start.date()), str(slice.end.date()))
        y = pd.Series([0.1, 0.2], index=pd.DatetimeIndex(sessions[:2]), name="target")
        return y


def test_dataset_alignment():
    cal = TradingCalendar("XNYS", tz="UTC")
    ctx = DataContext(sources={}, calendars={"XNYS": cal}, store=None)

    spec = DatasetSpec(
        universe=UniverseSpec(entities=["AAA", "BBB"]),
        time=TimeSpec(
            start=pd.Timestamp("2021-01-04", tz="UTC"),
            end=pd.Timestamp("2021-01-05", tz="UTC"),
            calendar="XNYS",
            grid="B",
        ),
        target=TargetRequest(template=DummyTarget()),
        features=[FeatureRequest(template=TinyTemplate())],
    )

    from alphaforge.time.grids import build_grid_utc

    grid = build_grid_utc(cal, spec.time.start, spec.time.end, spec.time.grid)
    assert len(grid) == 2

    art: DatasetArtifact = build_dataset(ctx, spec, persist=False)
    X = art.X
    y = art.y

    # index should be MultiIndex (ts_utc x entity), final rows trimmed by missingness policy
    assert X.index.names == ["ts_utc", "entity_id"]
    # After drop_if_any_nan, only the cell where the tiny feature exists remains
    assert len(X) == 1
    assert len(y) == 1
    # the tiny feature is present only in the first session-AAA cell
    grid = build_grid_utc(cal, spec.time.start, spec.time.end, spec.time.grid)
    assert X.loc[(grid[0], "AAA")]["f"] == 1.0


class FixedFrameTemplate:
    def __init__(self, frame):
        self.frame = frame

    def transform(self, ctx, params, slice, state):
        return FeatureFrame(
            self.frame.copy(),
            pd.DataFrame({"feature_id": self.frame.columns}).set_index("feature_id"),
            {},
        )


class FixedTargetTemplate:
    def __init__(self, series):
        self.series = series

    def transform(self, ctx, params, slice, state):
        return TargetFrame(self.series.copy(), {})


def _fixed_spec(features, target, *, grid="B", policy="keep", join="outer"):
    return DatasetSpec(
        universe=UniverseSpec(["AAA"]),
        time=TimeSpec(pd.Timestamp("2021-01-04", tz="UTC"), pd.Timestamp("2021-01-05T23:59:59Z"), grid=grid),
        features=[FeatureRequest(FixedFrameTemplate(frame)) for frame in features],
        target=TargetRequest(FixedTargetTemplate(target)),
        missingness=MissingnessPolicy(policy),
        join_policy=JoinPolicy(join),
    )


def test_nonempty_feature_requires_entity_level():
    calendar = TradingCalendar("XNYS", tz="UTC")
    ctx = DataContext(sources={}, calendars={"XNYS": calendar}, store=None)
    dates = pd.DatetimeIndex(["2021-01-04", "2021-01-05"], tz="UTC")
    spec = _fixed_spec([pd.DataFrame({"feature": [1.0, 2.0]}, index=dates)],
                       pd.Series([1.0, 2.0], index=dates))
    with pytest.raises(ValueError, match="timestamp and entity levels"):
        build_dataset(ctx, spec, persist=False)


@pytest.mark.parametrize("multiindex", [False, True])
@pytest.mark.parametrize("grid,times", [
    ("B", ["2021-01-04T00:00:00Z", "2021-01-05T00:00:00Z"]),
    ("B", ["2021-01-04T16:00:00Z", "2021-01-05T16:00:00Z"]),
    ("B", ["2021-01-04T00:00:00Z", "2021-01-05T16:00:00Z"]),
    ("5min", ["2021-01-04T09:35:00Z", "2021-01-05T09:40:00Z"]),
])
def test_feature_and_target_timestamps_align_consistently(multiindex, grid, times):
    ctx = DataContext(sources={}, calendars={"XNYS": TradingCalendar("XNYS")}, store=None)
    index = pd.MultiIndex.from_product([pd.to_datetime(times), ["AAA"]], names=["ts_utc", "entity_id"])
    frame = pd.DataFrame({"f": [1., 2.]}, index=index)
    target = pd.Series([10., 20.], index=index if multiindex else pd.to_datetime(times))
    artifact = build_dataset(ctx, _fixed_spec([frame], target, grid=grid, policy="drop_if_any_nan"), persist=False)
    assert artifact.X["f"].tolist() == [1., 2.]
    assert artifact.y.tolist() == [10., 20.]
    pd.testing.assert_index_equal(artifact.X.index, artifact.y.index)


@pytest.mark.parametrize("mixed_output", ["feature", "target_series", "target_panel"])
def test_daily_alignment_prefers_explicit_close_over_same_session_label(mixed_output):
    ctx = DataContext(sources={}, calendars={"XNYS": TradingCalendar("XNYS")}, store=None)
    closes = pd.to_datetime(["2021-01-04T16:00Z", "2021-01-05T16:00Z"])
    # Place the label after the explicit close so precedence cannot depend on row order.
    mixed = closes.insert(1, pd.Timestamp("2021-01-04T00:00Z"))
    feature_times = mixed if mixed_output == "feature" else closes
    target_times = mixed if mixed_output != "feature" else closes
    feature_index = pd.MultiIndex.from_product(
        [feature_times, ["AAA"]], names=["ts_utc", "entity_id"],
    )
    target_index = target_times if mixed_output == "target_series" else pd.MultiIndex.from_product(
        [target_times, ["AAA"]], names=["ts_utc", "entity_id"],
    )
    feature_values = [1., -1., 2.] if mixed_output == "feature" else [1., 2.]
    target_values = [10., -10., 20.] if mixed_output != "feature" else [10., 20.]
    feature = pd.DataFrame({"f": feature_values}, index=feature_index)
    target = pd.Series(target_values, index=target_index)

    artifact = build_dataset(ctx, _fixed_spec([feature], target), persist=False)

    assert artifact.X["f"].tolist() == [1., 2.]
    assert artifact.y.tolist() == [10., 20.]
    pd.testing.assert_index_equal(artifact.X.index, artifact.y.index)


@pytest.mark.parametrize("names", [["date", "entity_id"], [None, None]])
def test_target_alignment_accepts_legacy_two_level_index_names(names):
    ctx = DataContext(sources={}, calendars={"XNYS": TradingCalendar("XNYS")}, store=None)
    closes = pd.to_datetime(["2021-01-04T16:00Z", "2021-01-05T16:00Z"])
    features = pd.DataFrame(
        {"f": [1., 2.]},
        index=pd.MultiIndex.from_product([closes, ["AAA"]], names=["ts_utc", "entity_id"]),
    )
    target = pd.Series(
        [10., 20.],
        index=pd.MultiIndex.from_product([closes, ["AAA"]], names=names),
    )

    artifact = build_dataset(ctx, _fixed_spec([features], target), persist=False)

    assert artifact.y.tolist() == [10., 20.]
    pd.testing.assert_index_equal(artifact.X.index, artifact.y.index)


@pytest.mark.parametrize("policy", ["keep", "drop_if_any_nan"])
def test_empty_feature_preserves_schema_and_missingness(policy):
    ctx = DataContext(sources={}, calendars={"XNYS": TradingCalendar("XNYS")}, store=None)
    index = pd.MultiIndex.from_arrays([pd.DatetimeIndex([], tz="UTC"), []], names=["ts_utc", "entity_id"])
    frame = pd.DataFrame({"missing": pd.Series(dtype=float)}, index=index)
    target = pd.Series([10., 20.], index=pd.date_range("2021-01-04", periods=2, tz="UTC"))
    artifact = build_dataset(ctx, _fixed_spec([frame], target, policy=policy), persist=False)
    assert list(artifact.X.columns) == ["missing"]
    assert list(artifact.catalog.index) == ["missing"]
    assert artifact.meta["n_features"] == 1
    assert len(artifact.X) == (2 if policy == "keep" else 0)
    assert artifact.X["missing"].isna().all()
    pd.testing.assert_index_equal(artifact.X.index, artifact.y.index)


@pytest.mark.parametrize("join", ["inner", "outer"])
def test_join_composes_source_rows_before_evaluation_grid(join):
    ctx = DataContext(sources={}, calendars={"XNYS": TradingCalendar("XNYS")}, store=None)
    index = pd.MultiIndex.from_product([pd.date_range("2021-01-04", periods=2, tz="UTC"), ["AAA"]], names=["ts_utc", "entity_id"])
    first = pd.DataFrame({"a": [1., 2.]}, index=index)
    second = pd.DataFrame({"b": [3.]}, index=index[1:])
    target = pd.Series([10., 20.], index=index)
    artifact = build_dataset(ctx, _fixed_spec([first, second], target, join=join), persist=False)
    assert len(artifact.X) == 2
    assert artifact.X.iloc[1].tolist() == [2., 3.]
    assert pd.isna(artifact.X.iloc[0]["b"])
    if join == "inner":
        assert pd.isna(artifact.X.iloc[0]["a"])
    else:
        assert artifact.X.iloc[0]["a"] == 1.


def test_inner_join_preserves_explicit_row_support_of_zero_column_frame():
    ctx = DataContext(sources={}, calendars={"XNYS": TradingCalendar("XNYS")}, store=None)
    closes = pd.to_datetime(["2021-01-04T16:00Z", "2021-01-05T16:00Z"])
    index = pd.MultiIndex.from_product([closes, ["AAA"]], names=["ts_utc", "entity_id"])
    feature = pd.DataFrame({"f": [1., 2.]}, index=index)
    feature_without_columns = pd.DataFrame(index=index[1:])
    target = pd.Series([10., 20.], index=index)

    spec = _fixed_spec([feature, feature_without_columns], target, join="inner")
    artifact = build_dataset(ctx, spec, persist=False)

    assert pd.isna(artifact.X.iloc[0]["f"])
    assert artifact.X.iloc[1]["f"] == 2.


def test_midnight_event_timestamps_are_preserved():
    ctx = DataContext(sources={}, calendars={"XNYS": TradingCalendar("XNYS")}, store=None)
    times = pd.date_range("2021-01-04", periods=2, tz="UTC")
    index = pd.MultiIndex.from_product([times, ["AAA"]], names=["ts_utc", "entity_id"])
    frame = pd.DataFrame({"f": [1., 2.]}, index=index)
    target = pd.Series([10., 20.], index=times)
    spec = _fixed_spec([frame], target, grid=EventGrid(name="midnight", index=times), policy="drop_if_any_nan")
    artifact = build_dataset(ctx, spec, persist=False)
    pd.testing.assert_index_equal(artifact.X.index, index)
    assert artifact.y.tolist() == [10., 20.]
