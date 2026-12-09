"""Trend-hold lane: hold BTC/ETH only while above SMA(100), otherwise cash. Evaluated BEFORE any paper trading.

Why this exists: the daily-trading hypotheses were all rejected (README, Phase 3). A naive SMA100 filter was the one
benchmark that did not lose, so the owner chose to test it as a lane. It was spotted AFTER seeing results, so it is
declared in the ledger now and judged with the same strict, trial-adjusted bar as everything else.

Declared variants (parameters fixed here; changing one is a new trial):
  equal_weight_sma100   each day hold an equal slice of every coin whose close is above its SMA100
  single_coin_sma100    hold ONE coin: the one above its SMA100 (higher 28d return if both), else cash
Rules: yesterday's signal drives today's return (no look-ahead); cost charged on the traded fraction, one way
= fee + spread/2 + slippage from quant.costs (same as the benchmark).
Pass bar (PROMISING needs ALL): trial-adjusted p < 0.05 under the worst of block lengths 5/10/20 days; Sharpe > 0 in both
halves; still positive CAGR with fees x2; max drawdown better than buy-and-hold.
Tests: tests/unit/test_trend_lane.py
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant.costs import RESEARCH_TAKER
from quant.indicators.core import sma
from quant.research.benchmarks import _close_matrix, buy_and_hold_equity, equity_stats
from quant.research.ledger import Ledger
from quant.research.stats import p_mean_le_zero, sidak_adjust

BLOCKS = (5.0, 10.0, 20.0)
HYPOTHESIS = "Hold BTC/ETH only while above SMA100, else cash; beats cash after costs, robustly, in both halves"


@dataclass(frozen=True)
class TrendVariant:
    name: str
    mode: str = "equal_weight"        # equal_weight | single_coin
    sma_n: int = 100
    mom_n: int = 28
    fee_mult: float = 1.0


def declared_variants() -> list[TrendVariant]:
    return [TrendVariant("equal_weight_sma100", "equal_weight"), TrendVariant("single_coin_sma100", "single_coin")]


def one_way_cost_pct(fee_mult: float = 1.0) -> float:
    c = RESEARCH_TAKER
    return c.entry_fee_pct * fee_mult + c.spread_pct / 2 + c.slippage_pct


def weights(px: pd.DataFrame, v: TrendVariant) -> pd.DataFrame:
    above = pd.DataFrame({s: px[s] > sma(px[s], v.sma_n) for s in px.columns})
    if v.mode == "equal_weight":
        w = above.astype(float) / px.shape[1]
    elif v.mode == "single_coin":
        mom = px / px.shift(v.mom_n) - 1
        score = mom.where(above).to_numpy(dtype=float)               # NaN where a coin is not above its SMA
        has = ~np.isnan(score).all(axis=1)                           # False on days when nothing qualifies -> cash
        best = np.argmax(np.where(np.isnan(score), -np.inf, score), axis=1)
        w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
        for j, s in enumerate(px.columns):
            w[s] = (has & (best == j)).astype(float)
    else:
        raise ValueError(f"unknown mode {v.mode!r}")
    return w.shift(1).fillna(0.0)                                    # yesterday's decision drives today's return


def daily_returns(px: pd.DataFrame, v: TrendVariant) -> pd.Series:
    w = weights(px, v)
    rets = px.pct_change().fillna(0.0)
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    return (w * rets).sum(axis=1) - turnover * one_way_cost_pct(v.fee_mult) / 100


def _sharpe(r: pd.Series) -> float | None:
    return float(r.mean() / r.std() * np.sqrt(365)) if len(r) > 2 and r.std() > 0 else None


def evaluate(daily: dict[str, pd.DataFrame], v: TrendVariant, ledger: Ledger, n_boot: int = 5000) -> dict[str, Any]:
    exp_id = ledger.declare(f"trend_{v.name}", asdict(v), HYPOTHESIS)         # declared before it runs
    px = _close_matrix(daily)
    r = daily_returns(px, v)
    eq = (1 + r).cumprod()
    st = equity_stats(eq)
    bh = equity_stats(buy_and_hold_equity(daily))
    stressed = equity_stats((1 + daily_returns(px, TrendVariant(**{**asdict(v), "fee_mult": 2.0}))).cumprod())
    mid = len(r) // 2
    sh = {"H1": _sharpe(r.iloc[:mid]), "H2": _sharpe(r.iloc[mid:])}
    n_trials = ledger.n_trials()
    p_block = {f"b{b:g}": round(p_mean_le_zero(r.to_numpy()[60:], b, n_boot), 4) for b in BLOCKS}   # skip SMA warm-up
    worst = max(p_block.values())
    p_adj = sidak_adjust(worst, n_trials)
    checks = {"p_adj<0.05": p_adj < 0.05,
              "sharpe_both_halves>0": all((s or -1) > 0 for s in sh.values()),
              "fees_x2_cagr>0": stressed["cagr_pct"] > 0,
              "maxdd_better_than_buy_and_hold": st["max_dd_pct"] > bh["max_dd_pct"]}
    verdict = "PROMISING" if all(checks.values()) else "REJECT"
    out = {"variant": asdict(v), "stats": st, "buy_and_hold": bh, "fees_x2": stressed, "sharpe_halves": sh,
           "p_by_block": p_block, "p_adj_sidak": round(p_adj, 4), "n_trials": n_trials,
           "time_in_market_pct": round(float((weights(px, v).sum(axis=1) > 0).mean() * 100), 1),
           "checks": checks, "verdict": verdict}
    ledger.record(exp_id, {k: out[k] for k in ("stats", "p_by_block", "p_adj_sidak", "checks")}, verdict)
    return out


def run_lane(h4: dict[str, pd.DataFrame], ledger: Ledger) -> dict[str, Any]:
    from quant.signals.daily_models import _daily
    daily = _daily(h4)
    res = {v.name: evaluate(daily, v, ledger) for v in declared_variants()}
    return {"results": res, "eligible_for_paper": [k for k, r in res.items() if r["verdict"] == "PROMISING"]}
