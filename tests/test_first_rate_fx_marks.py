from datetime import date, time
from hashlib import sha256

import pandas as pd
import pytest

from alphaforge.futures.raw_bars import FirstRateBarsAdapter, FirstRateBarsConfig


def test_exact_fx_close_marks_keep_source_and_dst_availability(tmp_path):
    path = tmp_path / "EURUSD_full_5min.txt"
    path.write_text(
        "20240308,12:00:00,1,1,1,1,1\n"
        "20240308,16:55:00,1,1,1,2,1\n"
        "20240311,12:00:00,1,1,1,3,1\n"
        "20240311,12:05:00,1,1,1,4,1\n"
        "20240312,12:00:00,1,1,1,5,1\n"
    )
    adapter = FirstRateBarsAdapter(FirstRateBarsConfig(fx_source_dir=tmp_path))
    selection = adapter.read_fx_close_marks(
        "EURUSD", bar_starts=(time(12), time(16, 55)), end=date(2024, 3, 11)
    )
    assert selection.data["close"].tolist() == [1, 2, 3]
    assert selection.data["available_at_utc"].tolist() == [
        pd.Timestamp("2024-03-08 17:05Z"),
        pd.Timestamp("2024-03-08 22:00Z"),
        pd.Timestamp("2024-03-11 16:05Z"),
    ]
    assert selection.source_file == path.name
    assert selection.sha256 == sha256(path.read_bytes()).hexdigest()
    empty = adapter.read_fx_close_marks("EURUSD", bar_starts=(time(10),))
    assert empty.data.empty


def test_invalid_or_duplicate_exact_close_requests_fail(tmp_path):
    path = tmp_path / "EURUSD_full_5min.txt"
    path.write_text("20240102,12:00:00,1,1,1,1,1\n" * 2)
    adapter = FirstRateBarsAdapter(FirstRateBarsConfig(fx_source_dir=tmp_path))
    with pytest.raises(ValueError, match="unique bar-start"):
        adapter.read_fx_close_marks("EURUSD", bar_starts=(time(12), time(12)))
    with pytest.raises(FileNotFoundError, match="no source"):
        adapter.read_fx_close_marks("USDJPY", bar_starts=(time(12),))
    with pytest.raises(ValueError, match="Duplicate close"):
        adapter.read_fx_close_marks("EURUSD", bar_starts=(time(12),))
