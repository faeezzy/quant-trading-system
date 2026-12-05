"""Benchmarks a strategy must beat to deserve capital: buy-and-hold and a naive trend filter, on the same bars."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant.indicators.core import sma


def equity_stats(eq: pd.Series, periods_per_year: int = 365) -> dict:
    """CAGR, annualised vol, Sharpe (rf=0) and max drawdown of an equity curve."""
    eq = eq.astype(float)
    rets = eq.pct_change().dropna()
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    vol = float(rets.std() * np.sqrt(periods_per_year)) if len(rets) > 1 else 0.0
    dd = (eq / eq.cummax() - 1).min()
    return {"total_return_pct": round(float((eq.iloc[-1] / eq.iloc[0] - 1) * 100), 2),
            "cagr_pct": round(float(((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1) * 100), 2),
            "vol_pct": round(vol * 100, 2),
            "sharpe": round(float(rets.mean() / rets.std() * np.sqrt(periods_per_year)), 2) if rets.std() > 0 else None,
            "max_dd_pct": round(float(dd * 100), 2)}


def _close_matrix(daily: dict[str, pd.DataFrame]) -> pd.DataFrame:
    cols = {s: d.set_index(pd.to_datetime(d["open_time"], unit="s"))["close"] for s, d in daily.items()}
    return pd.DataFrame(cols).dropna()


def buy_and_hold_equity(daily: dict[str, pd.DataFrame], cost_pct: float = 0.3) -> pd.Series:
    """Equal-weight buy-and-hold, rebalanced never; one entry cost (cost_pct of notional) charged up front."""
    px = _close_matrix(daily)
    w = (1 - cost_pct / 100) / px.shape[1]
    return (px / px.iloc[0] * w).sum(axis=1)


def sma_filter_equity(daily: dict[str, pd.DataFrame], sma_n: int = 100, cost_pct: float = 0.3) -> pd.Series:
    """Naive trend filter: each day hold an equal-weight slice of every coin whose close is above its SMA(n), else cash.

    Uses yesterday's signal for today's return (no look-ahead); charges cost_pct on the traded fraction each day."""
    px = _close_matrix(daily)
    rets = px.pct_change().fillna(0.0)
    above = pd.DataFrame({s: px[s] > sma(px[s], sma_n) for s in px.columns})
    w = above.shift(1).fillna(False).astype(float) / px.shape[1]
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    port = (w * rets).sum(axis=1) - turnover * cost_pct / 100
    return (1 + port).cumprod()
