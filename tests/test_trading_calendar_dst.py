import pandas as pd

from alphaforge.time.calendar import TradingCalendar


def test_xnys_session_close_shifts_across_dst():
    # Winter (no DST): 2021-01-04 close should be 21:00 UTC
    cal = TradingCalendar("XNYS", tz="America/New_York")
    close_winter = cal.session_close_utc(pd.Timestamp("2021-01-04"))
    assert close_winter == pd.Timestamp("2021-01-04T21:00:00Z")

    # Summer (DST): 2021-07-06 close should be 20:00 UTC (16:00 ET -> 20:00 UTC)
    close_summer = cal.session_close_utc(pd.Timestamp("2021-07-06"))
    assert close_summer == pd.Timestamp("2021-07-06T20:00:00Z")

    # verify trading minutes exist and are tz-aware
    mins = cal.trading_minutes_utc(
        pd.Timestamp("2021-07-06T00:00:00Z"),
        pd.Timestamp("2021-07-06T23:59:59Z"),
        freq="15min",
    )
    assert isinstance(mins, pd.DatetimeIndex)
    assert mins.tz is not None
    assert len(mins) == 26
    assert mins.min() == pd.Timestamp("2021-07-06T13:45:00Z")
    assert mins.max() == pd.Timestamp("2021-07-06T20:00:00Z")


def test_session_labels_keep_their_date_across_dst_boundaries():
    cal = TradingCalendar("XNYS", tz="America/New_York")
    for label, open_hour, close_hour in [
        ("2024-03-08", 14, 21),
        ("2024-03-11", 13, 20),
        ("2024-11-01", 13, 20),
        ("2024-11-04", 14, 21),
    ]:
        session = cal.sessions(label, label)[0]
        assert cal.session_open_utc(session) == pd.Timestamp(
            f"{label}T{open_hour}:30:00Z"
        )
        assert cal.session_close_utc(session) == pd.Timestamp(
            f"{label}T{close_hour}:00:00Z"
        )
