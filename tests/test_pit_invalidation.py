"""Derived missing revisions must invalidate previously available snapshots."""

import json

import duckdb
import pandas as pd
import pytest

from alphaforge.pit.accessor import PITAccessor
from alphaforge.pit.exceptions import PITValidationError
from alphaforge.pit.models import PITExpressionGraphSpec, PITExpressionNode
from alphaforge.pit.pipelines import PITPipelineSpec, PITPipelineStep
from alphaforge.pit.transforms import PITTransformSpec


@pytest.fixture
def pit():
    connection = duckdb.connect(":memory:")
    yield PITAccessor(connection)
    connection.close()


def _inputs(pit, *, include_revision=True):
    rows = [("A", "2024-01-02", 10.0), ("B", "2024-01-02", 2.0)]
    if include_revision:
        rows.extend([("B", "2024-01-03", 0.0), ("B", "2024-01-04", 4.0)])
    frame = pd.DataFrame(rows, columns=["series_key", "asof_utc", "value"])
    frame["obs_date"] = pd.Timestamp("2024-01-01")
    frame["asof_utc"] = pd.to_datetime(frame["asof_utc"], utc=True)
    pit.upsert_pit_observations(frame)


def _ratio():
    return PITTransformSpec(
        "A", "RATIO", op="binary", params={"right_series_key": "B", "operator": "div"}
    )


def _assert_invalidation(pit, key, before, after):
    obs = pd.Timestamp("2024-01-01", tz="UTC")
    assert pit.get_snapshot(key, pd.Timestamp("2024-01-02", tz="UTC"))[obs] == before
    assert pd.isna(pit.get_snapshot(key, pd.Timestamp("2024-01-03", tz="UTC"))[obs])
    assert pit.get_snapshot(key, pd.Timestamp("2024-01-04", tz="UTC"))[obs] == after
    multi = pit.get_snapshot_multi([key], pd.Timestamp("2024-01-03", tz="UTC"))
    assert len(multi) == 1
    assert pd.isna(multi.iloc[0]["value"])
    assert multi.iloc[0]["source_asof_utc"] == pd.Timestamp("2024-01-03", tz="UTC")


def test_binary_missing_revision_is_visible_in_preview_and_snapshot(pit):
    _inputs(pit)
    preview = pit.preview_transform(_ratio())
    missing = preview[preview["asof_utc"] == pd.Timestamp("2024-01-03", tz="UTC")]
    assert len(missing) == 1
    assert missing["value"].isna().all()
    pit.apply_transform(_ratio())
    _assert_invalidation(pit, "RATIO", 5.0, 2.5)
    lineage = json.loads(missing.iloc[0]["meta_json"])
    assert lineage["source_asof_by_series_utc"]["B"] == "2024-01-03T00:00:00+00:00"


@pytest.mark.parametrize("engine", ["python", "duckdb"])
def test_pipeline_propagates_missing_revisions_through_single_input_transform(pit, engine):
    _inputs(pit)
    pipeline = PITPipelineSpec(
        steps=(
            PITPipelineStep(name="ratio", spec=_ratio()),
            PITPipelineStep(
                name="rolling",
                spec=PITTransformSpec(
                    "RATIO", "ROLLING", op="rolling", params={"window": 1}, engine=engine
                ),
                depends_on=("ratio",),
            ),
        )
    )
    preview = pit.preview_pipeline(pipeline)
    assert preview.loc[
        preview["asof_utc"] == pd.Timestamp("2024-01-03", tz="UTC"), "value"
    ].isna().sum() == 1
    pit.apply_pipeline(pipeline)
    _assert_invalidation(pit, "ROLLING", 5.0, 2.5)


def test_coalesce_invalidates_when_all_inputs_become_missing(pit):
    _inputs(pit)
    pit.apply_transform(_ratio())
    pit.apply_transform(
        PITTransformSpec("RATIO", "COALESCED", op="coalesce", params={"other_series_keys": ["EMPTY"]})
    )
    _assert_invalidation(pit, "COALESCED", 5.0, 2.5)


def test_splice_invalidates_an_output_that_loses_its_calibration(pit):
    _inputs(pit)
    pit.apply_transform(
        PITTransformSpec("A", "SPLICED", op="splice",
                         params={"right_series_key": "B", "adjustment": "ratio"})
    )
    _assert_invalidation(pit, "SPLICED", 10.0, 10.0)


def test_expression_graph_propagates_missing_revisions(pit):
    _inputs(pit)
    graph = PITExpressionGraphSpec(
        nodes=(
            PITExpressionNode("ratio", "RATIO", "a / b", {"a": "A", "b": "B"}),
            PITExpressionNode("scaled", "SCALED", "r * 2", {"r": "RATIO"}, depends_on=("ratio",)),
        )
    )
    pit.apply_expression_graph(graph)
    _assert_invalidation(pit, "SCALED", 10.0, 5.0)


def test_bounded_transform_invalidates_a_persisted_prior_value(pit):
    _inputs(pit, include_revision=False)
    pit.apply_transform(_ratio())
    _inputs(pit)
    start = pd.Timestamp("2024-01-03", tz="UTC")
    pit.apply_transform(_ratio(), start_asof=start)
    _assert_invalidation(pit, "RATIO", 5.0, 2.5)


@pytest.mark.parametrize("overwrite", [False, True])
def test_recomputing_a_corrected_vintage_replaces_its_old_derived_value(pit, overwrite):
    _inputs(pit, include_revision=False)
    pit.apply_transform(_ratio())
    pit.upsert_pit_observations(pd.DataFrame({
        "series_key": ["B"], "obs_date": [pd.Timestamp("2024-01-01")],
        "asof_utc": [pd.Timestamp("2024-01-02", tz="UTC")], "value": [0.0],
    }))
    preview = pit.preview_transform(_ratio())
    assert len(preview) == 1
    assert preview["value"].isna().all()
    pit.apply_transform(_ratio(), overwrite=overwrite)
    snapshot = pit.get_snapshot("RATIO", pd.Timestamp("2024-01-02", tz="UTC"))
    assert len(snapshot) == 1
    assert snapshot.isna().all()
    pit.apply_transform(_ratio(), overwrite=overwrite)
    replay = pit.preview_transform(_ratio())
    pd.testing.assert_frame_equal(replay, preview)


def test_initial_missing_outputs_remain_omitted_and_strict_ingestion_still_rejects_null(pit):
    _inputs(pit)
    initial = PITTransformSpec("A", "LAG", op="lag", params={"periods": 1})
    assert pit.preview_transform(initial).empty
    raw = pd.DataFrame(
        {"series_key": ["RAW"], "obs_date": [pd.Timestamp("2024-01-01")],
         "asof_utc": [pd.Timestamp("2024-01-02", tz="UTC")], "value": [None]}
    )
    with pytest.raises(PITValidationError, match="null_required_rows"):
        pit.upsert_pit_observations(raw)


@pytest.mark.parametrize("kind", ["transform", "graph", "revision_path"])
def test_missing_output_preserves_a_different_producer_at_the_same_vintage(pit, kind):
    asof = pd.Timestamp("2024-01-02", tz="UTC")
    pit.upsert_pit_observations(pd.DataFrame({
        "series_key": ["A", "B", "OUT"],
        "obs_date": pd.Timestamp("2024-01-01"),
        "asof_utc": asof,
        "value": [10.0, 0.0, 42.0],
        "source": ["raw", "raw", "raw"],
    }))
    if kind == "transform":
        spec = PITTransformSpec("A", "OUT", op="binary",
                                params={"right_series_key": "B", "operator": "div"})
        pit.apply_transform(spec)
    elif kind == "graph":
        node = PITExpressionNode("ratio", "OUT", "a / b", {"a": "A", "b": "B"})
        pit.apply_expression_graph(PITExpressionGraphSpec(nodes=(node,)))
    else:
        spec = PITTransformSpec("A", "OUT", axis="revision_path", op="lag", params={"periods": 1})
        pit.apply_transform(spec, allow_experimental=True)
    assert pit.get_snapshot("OUT", asof).tolist() == [42.0]
    assert pit.conn.execute(
        "SELECT source FROM pit_observations WHERE series_key = 'OUT'"
    ).fetchall() == [("raw",)]


@pytest.mark.parametrize("bounded", [False, True])
def test_missing_output_preserves_a_different_producer_between_vintages(pit, bounded):
    _inputs(pit, include_revision=False)
    pit.apply_transform(_ratio())
    _inputs(pit)
    cutoff = pd.Timestamp("2024-01-03", tz="UTC")
    pit.upsert_pit_observations(pd.DataFrame({
        "series_key": ["RATIO"],
        "obs_date": [pd.Timestamp("2024-01-01")],
        "asof_utc": [pd.Timestamp("2024-01-02T12:00Z")],
        "value": [42.0],
        "source": ["raw"],
    }))
    pit.apply_transform(_ratio(), start_asof=cutoff if bounded else None)
    assert pit.get_snapshot("RATIO", cutoff).tolist() == [42.0]
    assert pit.get_snapshot("RATIO", pd.Timestamp("2024-01-04", tz="UTC")).tolist() == [2.5]


@pytest.mark.parametrize("raw_vintage", ["2024-01-02T12:00Z", "2024-01-03T00:00Z"])
def test_revision_path_missing_output_preserves_a_different_producer_after_own_value(pit, raw_vintage):
    _inputs(pit)
    pit.apply_transform(_ratio())
    spec = PITTransformSpec("RATIO", "REVISION_MEAN", axis="revision_path", op="rolling",
                            params={"window": 1})
    pit.upsert_pit_observations(pd.DataFrame({
        "series_key": ["REVISION_MEAN"],
        "obs_date": [pd.Timestamp("2024-01-01")],
        "asof_utc": [pd.Timestamp(raw_vintage)],
        "value": [42.0],
        "source": ["raw"],
    }))
    pit.apply_transform(spec, allow_experimental=True)
    assert pit.get_snapshot("REVISION_MEAN", pd.Timestamp("2024-01-03", tz="UTC")).tolist() == [42.0]
    assert pit.get_snapshot("REVISION_MEAN", pd.Timestamp("2024-01-04", tz="UTC")).tolist() == [2.5]


@pytest.mark.parametrize("engine", ["python", "duckdb"])
def test_revision_path_retains_missing_transitions(pit, engine):
    _inputs(pit)
    pit.apply_transform(_ratio())
    spec = PITTransformSpec("RATIO", "REVISION_MEAN", axis="revision_path", op="rolling",
                            params={"window": 1}, engine=engine)
    pit.apply_transform(spec, allow_experimental=True)
    _assert_invalidation(pit, "REVISION_MEAN", 5.0, 2.5)


@pytest.mark.parametrize("engine", ["python", "duckdb"])
def test_revision_path_replays_a_corrected_initial_missing_value(pit, engine):
    _inputs(pit, include_revision=False)
    pit.apply_transform(_ratio())
    spec = PITTransformSpec("RATIO", "REVISION_MEAN", axis="revision_path", op="rolling",
                            params={"window": 1}, engine=engine)
    pit.apply_transform(spec, allow_experimental=True)
    pit.upsert_pit_observations(pd.DataFrame({
        "series_key": ["B"], "obs_date": [pd.Timestamp("2024-01-01")],
        "asof_utc": [pd.Timestamp("2024-01-02", tz="UTC")], "value": [0.0],
    }))
    pit.apply_transform(_ratio())
    pit.apply_transform(spec, allow_experimental=True)
    assert pit.get_snapshot("REVISION_MEAN", pd.Timestamp("2024-01-02", tz="UTC")).isna().all()
    replay = pit.preview_transform(spec, allow_experimental=True)
    assert len(replay) == 1
    assert replay["value"].isna().all()
