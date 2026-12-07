"""The legacy date bridge must not invent stronger temporal guarantees."""

from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from alphaforge.data.adapter import SourceAdapterBase
from alphaforge.data.contracts import DatasetContract
from alphaforge.data.types import FetchFailure, FetchResult
from alphaforge.pit.adapters.source_adapter_compat import SourceAdapterPITCompat
from alphaforge.pit.exceptions import PITContractError, PITNotSupportedError
from alphaforge.pit.observation import SeriesMetadata


class _Adapter(SourceAdapterBase):
    source_name = "provider"
    datasets = frozenset({"macro.demo"})

    def __init__(self, *, kind="revisions", precision="date", basis="release"):
        self.contract = DatasetContract(
            frozenset({"value", "asof_utc"}), kind, precision, basis,
            supports_asof=kind != "observations",
        )
        self.result = FetchResult(
            pd.DataFrame({
                "series_key": ["raw.x", "raw.x"],
                "obs_date": pd.to_datetime(["2025-01-01"] * 2, utc=True),
                "asof_utc": pd.to_datetime(["2025-01-02", "2025-01-03"], utc=True),
                "value": [1.0, 2.0],
            }),
            self.source_name, "macro.demo", kind != "observations", None,
            result_kind=kind, availability_precision=precision, availability_basis=basis,
        )
        self.queries = []

    def describe(self, dataset):
        return self.contract

    def fetch(self, query, **kwargs):
        self.queries.append(query)
        return self.result


@pytest.mark.parametrize("kind,precision,basis", [
    ("observations", "none", "none"),
    ("revisions", "timestamp", "release"),
    ("revisions", "date", "none"),
])
def test_bridge_rejects_unrepresentable_or_unknown_temporal_guarantees(kind, precision, basis):
    adapter = _Adapter(kind=kind, precision=precision, basis=basis)
    bridge = SourceAdapterPITCompat(adapter, "macro.demo")
    assert bridge.supports_pit("raw.x") is False
    with pytest.raises(PITNotSupportedError):
        bridge.fetch_asof("raw.x", date(2025, 1, 3))
    assert not adapter.queries


def test_bridge_rejects_legacy_adapter_without_descriptor():
    adapter = SourceAdapterBase()
    adapter.source_name = "legacy"
    adapter.datasets = frozenset({"macro.demo"})
    bridge = SourceAdapterPITCompat(adapter, "macro.demo")
    assert bridge.supports_pit("raw.x") is False
    with pytest.raises(PITNotSupportedError):
        bridge.fetch_asof("raw.x", date(2025, 1, 3))


def test_unsupported_vintage_listing_is_not_an_empty_history():
    with pytest.raises(NotImplementedError, match="vintage"):
        SourceAdapterPITCompat(_Adapter(), "macro.demo").list_vintages("raw.x")


def test_bridge_selects_one_latest_revision_and_preserves_date_semantics():
    adapter = _Adapter()
    bridge = SourceAdapterPITCompat(adapter, "macro.demo")
    metadata = SeriesMetadata("canonical.x", "US", "provider", "raw.x", "M", "ALFRED_REALTIME", units="index")
    observations = bridge.fetch_asof("canonical.x", date(2025, 1, 4), metadata=metadata)
    assert adapter.queries[0].entities == ["raw.x"]
    assert len(observations) == 1
    row = observations[0]
    assert (row.series_key, row.source_series_id, row.frequency, row.units) == ("canonical.x", "raw.x", "M", "index")
    assert row.asof_date == date(2025, 1, 4)
    assert row.vintage_date == date(2025, 1, 3)
    assert row.value == 2.0
    assert row.provenance["availability_precision"] == "date"
    assert row.provenance["availability_basis"] == "release"


def test_bridge_preserves_latest_metadata_after_an_older_null_revision():
    adapter = _Adapter()
    adapter.contract = replace(adapter.contract, columns=adapter.contract.columns | {"meta_json"})
    adapter.result.data["meta_json"] = [None, '{"release":"v2"}']
    adapter.result.data.loc[0, "value"] = float("nan")
    bridge = SourceAdapterPITCompat(adapter, "macro.demo")
    row, = bridge.fetch_asof("raw.x", date(2025, 1, 4))
    assert adapter.queries[0].columns == ["value", "meta_json"]
    assert row.value == 2.0
    assert row.provenance["source_meta_json"] == '{"release":"v2"}'


def test_bridge_uses_the_queried_utc_date_in_legacy_rows():
    adapter = _Adapter()
    bridge = SourceAdapterPITCompat(adapter, "macro.demo")
    row, = bridge.fetch_asof("raw.x", pd.Timestamp("2025-01-02T19:00-05:00"))
    assert adapter.queries[0].asof == pd.Timestamp("2025-01-03T00:00Z")
    assert row.asof_date == date(2025, 1, 3)


@pytest.mark.parametrize("mutation", ["partial", "missing_value", "intraday_release", "intraday_observation", "unknown_kind", "null_value", "unexpected_entity"])
def test_bridge_validates_result_before_lossy_conversion(mutation):
    adapter = _Adapter()
    result = adapter.result
    frame = result.data.copy()
    if mutation == "partial":
        result = replace(result, failures=(FetchFailure("raw.y", "unavailable"),))
    elif mutation == "missing_value":
        frame = frame.drop(columns="value")
    elif mutation == "intraday_release":
        frame.loc[0, "asof_utc"] += pd.Timedelta(hours=9)
    elif mutation == "intraday_observation":
        frame.loc[0, "obs_date"] += pd.Timedelta(hours=9)
    elif mutation == "unknown_kind":
        result = replace(result, result_kind=None)
    elif mutation == "null_value":
        frame.loc[1, "value"] = float("nan")
    else:
        frame.loc[0, "series_key"] = "unrequested"
    adapter.result = replace(result, data=frame)
    with pytest.raises(PITContractError):
        SourceAdapterPITCompat(adapter, "macro.demo").fetch_asof("raw.x", date(2025, 1, 4))


def test_bridge_snapshot_must_match_requested_cutoff():
    adapter = _Adapter(kind="snapshot", basis="snapshot")
    adapter.result = replace(adapter.result, snapshot_asof=pd.Timestamp("2025-01-03", tz="UTC"))
    bridge = SourceAdapterPITCompat(adapter, "macro.demo")
    assert bridge.supports_pit("raw.x") is True
    assert bridge.fetch_asof("raw.x", date(2025, 1, 3))[0].value == 2.0
    with pytest.raises(PITContractError, match="snapshot"):
        bridge.fetch_asof("raw.x", date(2025, 1, 4))


def test_bridge_validates_even_empty_result_schema():
    adapter = _Adapter()
    adapter.result = replace(adapter.result, data=pd.DataFrame())
    with pytest.raises(PITContractError, match="columns"):
        SourceAdapterPITCompat(adapter, "macro.demo").fetch_asof("raw.x", date(2025, 1, 4))
