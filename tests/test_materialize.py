import pickle

import numpy as np
import pandas as pd

from alphaforge.features.dag import LineageGraph
from alphaforge.features.frame import FeatureFrame
from alphaforge.features.ops import materialize
from alphaforge.features.realization import FeatureRealization, FitState
from alphaforge.features.template import ParamSpec, SliceSpec
from alphaforge.store.cache import MaterializationPolicy


class CallCountingTemplate:
    name = "counting"
    version = "1.0"
    param_space = {"p": ParamSpec("int", default=1)}

    def __init__(self):
        self.calls = 0

    def requires(self, params):
        return []

    def fit(self, ctx, params, fit_slice):
        return None

    def transform(self, ctx, params, slice, state):
        self.calls += 1
        idx = pd.MultiIndex.from_product(
            [[pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02")], ["AAA"]],
            names=["ts_utc", "entity_id"],
        )
        col = f"f{params['p']}"
        X = pd.DataFrame({col: np.arange(len(idx))}, index=idx)
        catalog = pd.DataFrame([{"feature_id": col, "family": "test"}]).set_index(
            "feature_id"
        )
        return FeatureFrame(X=X, catalog=catalog, meta={"ok": True})


def test_materialize_persist_and_cache(dummy_ctx):
    ctx, _, _ = dummy_ctx
    tmpl = CallCountingTemplate()

    sl = SliceSpec(
        start=pd.Timestamp("2020-01-01"),
        end=pd.Timestamp("2020-01-02"),
        entities=["AAA"],
        asof=None,
        grid="sessions:XNYS",
    )
    r = FeatureRealization(
        template=tmpl.name, version=tmpl.version, params={"p": 7}, slice=sl
    )

    # first run persists
    f1 = materialize(ctx, tmpl, r, MaterializationPolicy(persist_mode="always"))
    assert tmpl.calls == 1

    # second run should hit store.get_frame
    f2 = materialize(ctx, tmpl, r, MaterializationPolicy(persist_mode="always"))
    assert tmpl.calls == 1
    assert f1.X.equals(f2.X)


class MeanFitState(FitState):
    def __init__(self, mean):
        super().__init__("fixed-caller-id", {"mean": mean})


class FittedMeanTemplate(CallCountingTemplate):
    name = "fitted_mean"

    def fit(self, ctx, params, fit_slice):
        frame = ctx.sources["dummy"]._ohlcv
        dates = pd.to_datetime(frame["date"], utc=True)
        selected = frame.loc[
            (dates >= fit_slice.start) & (dates <= fit_slice.end)
            & frame["entity_id"].isin(fit_slice.entities)
        ]
        return MeanFitState(selected["close"].mean())

    def transform(self, ctx, params, slice, state):
        self.calls += 1
        idx = pd.MultiIndex.from_product(
            [[slice.start], slice.entities], names=["ts_utc", "entity_id"]
        )
        return FeatureFrame(
            pd.DataFrame({"fitted_mean": state.meta["mean"]}, index=idx),
            pd.DataFrame({"feature_id": ["fitted_mean"]}).set_index("feature_id"),
            {},
        )


def test_materialization_cache_separates_training_slices(dummy_ctx):
    ctx, _, _ = dummy_ctx
    template = FittedMeanTemplate()
    output_slice = SliceSpec(
        pd.Timestamp("2020-03-02", tz="UTC"),
        pd.Timestamp("2020-03-03", tz="UTC"), entities=["AAA"],
    )
    realization = FeatureRealization(template.name, template.version, {}, output_slice)
    policy = MaterializationPolicy(persist_mode="always")
    fit_slices = [
        SliceSpec(pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp(end, tz="UTC"), entities=["AAA"])
        for end in ["2020-01-10", "2020-01-20"]
    ]
    lineage = LineageGraph()
    first = materialize(ctx, template, realization, policy, fit_slice=fit_slices[0], lineage=lineage)
    second = materialize(ctx, template, realization, policy, fit_slice=fit_slices[1], lineage=lineage)
    again = materialize(ctx, template, realization, policy, fit_slice=fit_slices[0])
    assert template.calls == 2
    assert first.X.iloc[0, 0] != second.X.iloc[0, 0]
    pd.testing.assert_frame_equal(first.X, again.X)
    assert first.meta["realization_id"] != second.meta["realization_id"]
    state_ids = set()
    for result, fit_slice in zip([first, second], fit_slices):
        assert result.meta["fit_slice"] == fit_slice.__dict__
        assert lineage.nodes[result.meta["realization_id"]]["fit_slice"] == fit_slice.__dict__
        state_id = result.meta["fit_state_id"]
        assert state_id in lineage.nodes
        saved = pickle.loads(ctx.store.get_state(state_id))
        assert isinstance(saved, MeanFitState)
        assert saved.state_id == "fixed-caller-id"
        assert saved.meta["mean"] == result.X.iloc[0, 0]
        state_ids.add(state_id)
    assert len(state_ids) == 2


def test_default_fit_does_not_reuse_legacy_frame_with_unknown_training_slice(dummy_ctx):
    ctx, _, _ = dummy_ctx
    template = FittedMeanTemplate()
    output_slice = SliceSpec(
        pd.Timestamp("2020-03-02", tz="UTC"), pd.Timestamp("2020-03-03", tz="UTC"), entities=["AAA"]
    )
    realization = FeatureRealization(template.name, template.version, {}, output_slice)
    wrong_state = FitState("legacy", {"mean": -1000.})
    legacy_frame = template.transform(ctx, {}, output_slice, wrong_state)
    # ID generated by the pre-training-context format for this exact realization.
    legacy_id = "fitted_mean:1.0:83466af37ad3de94"
    ctx.store.put_frame(legacy_id, legacy_frame)
    result = materialize(ctx, template, realization, MaterializationPolicy(persist_mode="always"))
    expected = template.fit(ctx, {}, output_slice).meta["mean"]
    assert result.X.iloc[0, 0] == expected
    assert result.meta["realization_id"] == realization.id()
    assert result.meta["realization_id"] != legacy_id
    explicit = materialize(ctx, template, realization, MaterializationPolicy(persist_mode="always"), fit_slice=output_slice)
    assert explicit.meta["realization_id"] == result.meta["realization_id"]
    assert template.calls == 2  # one seeded legacy frame and one new computation
