"""Load stored candles as float DataFrames (the form every signal builder and the backtester expects)."""
from __future__ import annotations

import pandas as pd

from quant.database.candle_store import CandleStore


def load_frame(store: CandleStore, sym: str, tf: str) -> pd.DataFrame:
    df = pd.DataFrame(store.load(sym, tf)).rename(columns=str.lower).rename(columns={"time": "open_time"})
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    return df
