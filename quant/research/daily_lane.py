"""Phase 3: the DAILY-trading lane. Three hypotheses, declared in the ledger BEFORE any result is seen.

Honest framing: the repo's own research (README, 17 legacy variants) rejected every high-frequency variant after
costs. These hypotheses exist because the owner wants a daily-trading lane; they are tested on the same strict
standard and the expected outcome is REJECT. A REJECT is a successful result of this module, not a failure.

Rules baked in (do not edit after seeing results; a changed parameter is a NEW trial and must be re-declared):
  * signals use only bars that are complete at decision time; entries fill at the NEXT bar's open (engine rule)
  * every position is flat within `max_hold_bars` 4H bars (6 = one day): the "trade every day, no overnight carry" lane
  * costs: live taker fees + spread/slippage from quant.costs (not the optimistic maker assumption)
  * pass bar = d2.verdict (PROMISING) AND positive expR after fees x2 AND >= 40 trades
Hypotheses:
  H_A  trend_pullback    EMA20 > EMA50, close dipped below EMA20 but held EMA50, prior bar down -> buy the dip, 1-day hold
  H_B  rsi2_reversion    RSI(2) < 10 while close > SMA(100) -> buy; exit when RSI(2) > 60 or 1-day hold
  H_C  vol_breakout      close > highest high of previous 12 bars + 0.5 ATR, uptrend filter EMA50 -> 1-day hold
Tests: tests/unit/test_daily_lane.py
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from quant.backtest.engine import BTConfig, metrics, run
from quant.costs import research_costs, scale_costs
from quant.indicators.core import atr, ema, sma, wilder
from quant.research import d2
from quant.research.ledger import Ledger
from quant.research.stats import robustness

SYMBOLS = ["BTCIDR", "ETHIDR"]
HOLD_BARS = 6          # 6 x 4H = 24h
MIN_TRADES = 40


@dataclass(frozen=True)
class LaneVariant:
    name: str
    hypothesis: str
    stop_atr: float = 2.0
    hold_bars: int = HOLD_BARS
    fee_mult: float = 1.0
    slippage_mult: float = 1.0
    risk_pct: float = 0.25


HYPOTHESES = {
    "trend_pullback": "EMA20>EMA50; close<EMA20 and >EMA50 after a down bar -> buy the dip, flat within 24h",
    "rsi2_reversion": "RSI(2)<10 with close>SMA100 -> buy; exit RSI(2)>60 or 24h",
    "vol_breakout": "close > prior-12-bar high + 0.5ATR in an EMA50 uptrend -> 24h hold",
}


def declared_variants() -> list[LaneVariant]:
    return [LaneVariant(name, name) for name in HYPOTHESES]


def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up, dn = d.clip(lower=0), (-d).clip(lower=0)
    rs = wilder(up, n) / wilder(dn, n).replace(0, float("nan"))
    return (100 - 100 / (1 + rs)).fillna(100.0)


def build_frames(h4: dict[str, pd.DataFrame], hypothesis: str) -> dict[str, pd.DataFrame]:
    out = {}
    for s, df in h4.items():
        d = df.copy().sort_values("open_time").reset_index(drop=True)
        d["atr"] = atr(d["high"], d["low"], d["close"], 14)
        c = d["close"]
        e20, e50 = ema(c, 20), ema(c, 50)
        if hypothesis == "trend_pullback":
            sig = (e20 > e50) & (c < e20) & (c > e50) & (c < c.shift(1))
            exit_sig = pd.Series(False, index=d.index)
        elif hypothesis == "rsi2_reversion":
            r = rsi(c, 2)
            sig = (r < 10) & (c > sma(c, 100))
            exit_sig = r > 60
        elif hypothesis == "vol_breakout":
            hh = d["high"].shift(1).rolling(12).max()
            sig = (c > hh + 0.5 * d["atr"]) & (c > e50)
            exit_sig = pd.Series(False, index=d.index)
        else:
            raise ValueError(f"unknown hypothesis {hypothesis!r}")
        d["signal"] = (sig & d["atr"].notna()).fillna(False).astype(bool) & (d["volume"] > 0)
        d["exit_signal"] = exit_sig.fillna(False).astype(bool)
        out[s] = d
    return out


def _cfg(v: LaneVariant, symbols: list[str]) -> BTConfig:
    costs = {s: scale_costs(research_costs("taker", s), fee=v.fee_mult, slippage=v.slippage_mult) for s in symbols}
    return BTConfig(entry="taker", exit_mode="none", stop_atr_mult=v.stop_atr, max_hold_bars=v.hold_bars,
                    regime_exit=False, costs=costs[symbols[0]], costs_by_symbol=costs, risk_pct=v.risk_pct,
                    same_bar_rotation=True, max_allocation=500_000, daily_loss_pct=100, weekly_loss_pct=100)


def run_variant(h4: dict[str, pd.DataFrame], v: LaneVariant):
    frames = build_frames(h4, v.hypothesis)
    cfg = _cfg(v, list(frames))
    res = run(frames, cfg)
    return res, metrics(res, cfg.initial_equity)


def evaluate(h4: dict[str, pd.DataFrame], v: LaneVariant, ledger: Ledger) -> dict[str, Any]:
    exp_id = ledger.declare(f"lane_{v.name}", asdict(v), HYPOTHESES[v.hypothesis])      # declared before it runs
    res, m = run_variant(h4, v)
    t = res.trades
    rb: dict[str, Any] = {"n": 0}
    halves: dict[str, Any] = {}
    if len(t):
        years = pd.to_datetime(t["entry_time"], unit="s").dt.year.to_numpy()
        rb = robustness(t["r"].to_numpy(), years, ledger.n_trials())
        halves = d2._halves(t, res.equity)
    stress = {}
    for label, fee in (("fees_x2", 2.0),):
        sv = LaneVariant(**{**asdict(v), "fee_mult": fee})
        _, sm = run_variant(h4, sv)
        stress[label] = {"expR": sm.get("expectancy_r"), "net_pnl": sm.get("net_pnl"), "trades": sm["trades"]}
    verdict = d2.verdict(m, rb, halves)
    survives_fees = (stress["fees_x2"]["expR"] or -1) > 0
    final = verdict if (verdict != "REJECT" and survives_fees and m["trades"] >= MIN_TRADES) else "REJECT"
    out = {"variant": asdict(v), "metrics": m, "robustness": rb, "halves": halves, "stress": stress,
           "base_verdict": verdict, "verdict": final}
    ledger.record(exp_id, {"metrics": m, "robustness": rb, "stress": stress}, final)
    return out


def run_lane(h4: dict[str, pd.DataFrame], ledger: Ledger) -> dict[str, Any]:
    results = {v.name: evaluate(h4, v, ledger) for v in declared_variants()}
    return {"n_trials_after": ledger.n_trials(), "results": results,
            "eligible_for_paper": [k for k, r in results.items() if r["verdict"] != "REJECT"]}
