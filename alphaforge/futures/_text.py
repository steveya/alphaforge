"""Read the headerless First Rate OHLC(V) text formats."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd


def read_bar_text(
    path: Path,
    *,
    time_columns: Sequence[str],
    value_columns: Sequence[str],
) -> pd.DataFrame:
    columns = [*time_columns, *value_columns]
    try:
        frame = pd.read_csv(path, header=None, dtype={index: str for index in range(len(time_columns))})
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=columns)
    except pd.errors.ParserError as exc:
        raise ValueError(f"Expected {len(columns)} columns per row in {path}") from exc
    if len(frame.columns) != len(columns):
        raise ValueError(f"Expected {len(columns)} columns in {path}, got {len(frame.columns)}")
    frame.columns = columns
    try:
        values = frame[list(value_columns)].apply(pd.to_numeric, errors="raise")
    except ValueError as exc:
        raise ValueError(f"Expected numeric bar values in {path}") from exc
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"Expected finite bar values in {path}")
    return pd.concat([frame[list(time_columns)], values], axis=1)
