"""D2 (weekly momentum rotation) evaluation harness: variants, stress, risk table, benchmarks, verdict.

Every variant is declared in the ledger BEFORE it is run, so the trial count used for the multiple-testing
adjustment includes everything that was tried. Nothing here tunes parameters on the data: the strategy params
(lookback 28 / SMA100 / 3xATR stop) stay the pre-declared ones; only execution/sizing options vary.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from quant.backtest.engine import BTConfig, BTResult, metrics, run
from quant.costs import research_costs, scale_costs
from quant.research.benchmarks import buy_and_hold_equity, equity_stats, sma_filter_equity
from quant.research.ledger import Ledger
from quant.research.stats import robustness
from quant.signals import daily_models

HYPOTHESIS = "D2: weekly rank by 28d return over BTC/ETH; hold the top coin if 28d>0 and close>SMA100, else cash (3xATR stop)"


@dataclass(frozen=True)
class Variant:
    name: str
    same_bar_rotation: bool = True
    cooldown_bars: int = 0
    sizing: str = "fixed_fractional"
    risk_pct: float = 0.25
    target_vol_pct: float = 15.0
    fee_mult: float = 1.0
    slippage_mult: float = 1.0
    stop_atr: float = 3.0


def standard_variants() -> list[Variant]:
    return [
        Variant("legacy_engine", same_bar_rotation=False),            # reproduces the README numbers' execution model
        Variant("parity_baseline"),                                   # what the paper runner actually does
        Variant("parity_cooldown3", cooldown_bars=3),
        Variant("parity_cooldown7", cooldown_bars=7),
        Variant("parity_risk0.5", risk_pct=0.5),
        Variant("parity_risk1.0", risk_pct=1.0),
        Variant("parity_risk2.0", risk_pct=2.0),
        Variant("parity_voltarget10", sizing="vol_target", target_vol_pct=10),
        Variant("parity_voltarget15", sizing="vol_target", target_vol_pct=15),
        Variant("parity_voltarget20", sizing="vol_target", target_vol_pct=20),
    ]


def build_config(v: Variant, symbols: list[str], *, max_allocation: float = 500_000) -> BTConfig:
    costs = {s: scale_costs(research_costs("taker", s), fee=v.fee_mult, slippage=v.slippage_mult) for s in symbols}
    return BTConfig(entry="taker", exit_mode="none", stop_atr_mult=v.stop_atr, max_hold_bars=10_000, regime_exit=False,
                    costs=costs[symbols[0]], costs_by_symbol=costs, maker_fee_pct=0.1, sizing=v.sizing,
                    risk_pct=v.risk_pct, target_vol_pct=v.target_vol_pct, same_bar_rotation=v.same_bar_rotation,
                    cooldown_bars=v.cooldown_bars, max_allocation=max_allocation)


def run_variant(h4: dict[str, pd.DataFrame], v: Variant) -> tuple[BTResult, dict[str, Any], BTConfig]:
    frames = daily_models.weekly_rotation(h4)
    bt = build_config(v, list(frames))
    res = run(frames, bt)
    return res, metrics(res, bt.initial_equity), bt


def _halves(trades: pd.DataFrame, equity: pd.Series) -> dict[str, Any]:
    if trades.empty:
        return {}
    mid = equity.index[0] + (equity.index[-1] - equity.index[0]) / 2
    et = pd.to_datetime(trades["entry_time"], unit="s")
    out = {}
    for name, sel in (("H1", et < mid), ("H2", et >= mid)):
        tt = trades[sel]
        out[name] = {"n": int(len(tt)), "expR": round(float(tt["r"].mean()), 3) if len(tt) else None}
    return out


def verdict(m: dict, rb: dict, halves: dict) -> str:
    """PROMISING needs every one of: n>=40, PF>1.3, both halves positive, trial-adjusted p<0.05 under the worst
    block length, positive without the top-3 trades, and >=60% positive years. CANDIDATE adds n>=200."""
    if not rb.get("n"):
        return "REJECT"
    yp = rb["years_positive"].split("/")
    ok = (rb["n"] >= 40 and (m.get("profit_factor") or 0) > 1.3 and halves
          and all((h.get("expR") or -1) > 0 for h in halves.values())
          and rb["p_adj_sidak"] < 0.05 and (rb.get("expR_wo_top3") or -1) > 0
          and int(yp[0]) >= 0.6 * int(yp[1]))
    return ("CANDIDATE" if rb["n"] >= 200 else "PROMISING") if ok else "REJECT"


def evaluate(h4: dict[str, pd.DataFrame], v: Variant, ledger: Ledger) -> dict[str, Any]:
    exp_id = ledger.declare(v.name, asdict(v), HYPOTHESIS)        # declared before it is run
    res, m, bt = run_variant(h4, v)
    t = res.trades
    rb: dict[str, Any] = {"n": 0}
    halves: dict[str, Any] = {}
    if len(t):
        years = pd.to_datetime(t["entry_time"], unit="s").dt.year.to_numpy()
        rb = robustness(t["r"].to_numpy(), years, ledger.n_trials())
        halves = _halves(t, res.equity)
    verdict_str = verdict(m, rb, halves)
    out = {"variant": asdict(v), "metrics": m, "equity": equity_stats(res.equity), "robustness": rb, "halves": halves,
           "verdict": verdict_str, "events": res.events[:20], "config": {"sizing": bt.sizing}}
    ledger.record(exp_id, {"metrics": m, "robustness": rb}, verdict_str)
    return out


def benchmarks(h4: dict[str, pd.DataFrame], equity_index: pd.Index) -> dict[str, Any]:
    """Buy-and-hold and SMA-filter stats over exactly the strategy's evaluation window."""
    daily = {s: daily_models._daily({s: d})[s] for s, d in h4.items()}
    out = {}
    for name, eq in (("buy_and_hold_equal_weight", buy_and_hold_equity(daily)), ("sma100_filter_equal_weight", sma_filter_equity(daily))):
        eq = eq[(eq.index >= equity_index[0]) & (eq.index <= equity_index[-1])]
        out[name] = equity_stats(eq) if len(eq) > 2 else {}
    return out


def stress(h4: dict[str, pd.DataFrame], base: Variant) -> dict[str, Any]:
    out = {}
    for label, fee, slip in (("base", 1, 1), ("fees_x2", 2, 1), ("slippage_x2", 1, 2), ("both_x2", 2, 2)):
        v = Variant(**{**asdict(base), "name": f"{base.name}_{label}", "fee_mult": fee, "slippage_mult": slip})
        res, m, _ = run_variant(h4, v)
        out[label] = {"net_pnl": m.get("net_pnl"), "expR": m.get("expectancy_r"), "profit_factor": m.get("profit_factor"),
                      "trades": m["trades"]}
    return out


def full_report(h4: dict[str, pd.DataFrame], ledger: Ledger, variants: list[Variant] | None = None) -> dict[str, Any]:
    variants = variants or standard_variants()
    results = [evaluate(h4, v, ledger) for v in variants]
    base = next(v for v in variants if v.name == "parity_baseline") if any(v.name == "parity_baseline" for v in variants) else variants[0]
    res, _, _ = run_variant(h4, base)
    return {"n_trials_total": ledger.n_trials(), "variants": results,
            "benchmarks": benchmarks(h4, res.equity.index), "stress": stress(h4, base),
            "sharpe_note": "Sharpe of the strategy should be compared with the benchmarks at EQUAL volatility, not equal capital"}


def to_markdown(rep: dict[str, Any]) -> str:
    lines = ["# D2 research report", "", f"Total variants ever tried (incl. 17 legacy): **{rep['n_trials_total']}**", "",
             "| variant | trades | PF | expR | CAGR% | maxDD% | Sharpe | p(worst block) | p adj | verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["variants"]:
        m, e, rb = r["metrics"], r["equity"], r["robustness"]
        lines.append(f"| {r['variant']['name']} | {m['trades']} | {m.get('profit_factor')} | {m.get('expectancy_r')} | {e.get('cagr_pct')} | "
                     f"{e.get('max_dd_pct')} | {e.get('sharpe')} | {rb.get('p_worst_block')} | {rb.get('p_adj_sidak')} | {r['verdict']} |")
    lines += ["", "## Benchmarks (same window)", "", "| benchmark | CAGR% | vol% | Sharpe | maxDD% |", "|---|---|---|---|---|"]
    for k, e in rep["benchmarks"].items():
        lines.append(f"| {k} | {e.get('cagr_pct')} | {e.get('vol_pct')} | {e.get('sharpe')} | {e.get('max_dd_pct')} |")
    lines += ["", "## Cost stress (parity_baseline)", "", "| scenario | trades | net PnL IDR | expR | PF |", "|---|---|---|---|---|"]
    for k, s in rep["stress"].items():
        lines.append(f"| {k} | {s['trades']} | {s['net_pnl']} | {s['expR']} | {s['profit_factor']} |")
    return "\n".join(lines) + "\n"


