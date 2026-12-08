import numpy as np
import pandas as pd
import pytest

from alphaforge.time.return_panel import ReturnPanel


def records():
    return pd.DataFrame(
        [
            ("2020-01-31", "gross", "2020-02-29", 0.02),
            ("2020-01-31", "gross", "2020-04-30", 0.99),
            ("2020-01-31", "net", "2020-02-29", np.nan),
            ("2020-02-29", "gross", "2020-03-31", 0.04),
        ],
        columns=["observation", "series", "available_at", "return"],
    )


def panel(rows):
    return ReturnPanel.from_records(rows, snapshot="test", availability_basis="research_convention")


def test_as_of_keeps_missing_and_excludes_future_labels_and_revisions():
    earlier = panel(records()).as_of("2020-02-29")
    shuffled = panel(records().iloc[::-1]).as_of("2020-02-29")
    pd.testing.assert_frame_equal(earlier, shuffled)
    assert len(earlier) == 2
    assert earlier["return"].iloc[0] == 0.02
    assert pd.isna(earlier["return"].iloc[1])
    assert panel(records()).as_of("2020-04-30")["return"].iloc[0] == 0.99


@pytest.mark.parametrize("kind", ["availability", "duplicate", "schema"])
def test_invalid_records_fail_closed(kind):
    data = records()
    if kind == "availability":
        data.loc[0, "available_at"] = None
    elif kind == "duplicate":
        data = pd.concat([data, data.iloc[:1]], ignore_index=True)
    else:
        data["extra"] = 0.0
    with pytest.raises(ValueError):
        panel(data)


def test_utc_vintages_accept_mixed_iso_clocks_and_reject_numeric_dates():
    data = records()
    data.loc[1, "available_at"] = "2020-04-30T00:30:00+01:00"
    assert panel(data).as_of("2020-04-29T23:30:00Z")["return"].iloc[0] == 0.99
    with pytest.raises(ValueError, match="explicit date"):
        panel(data).as_of(20200429)
    data["observation"] = [20200131, 20200131, 20200131, 20200229]
    with pytest.raises(ValueError, match="explicit dates"):
        panel(data)


@pytest.mark.parametrize("value", [True, pd.Timestamp("2020-01-01"), pd.Timedelta(days=1), 1 + 2j])
def test_return_schema_rejects_non_decimal_values(value):
    data = records()
    data["return"] = data["return"].astype(object)
    data.loc[0, "return"] = value
    with pytest.raises(ValueError, match="real decimal"):
        panel(data)
