"""Wide indicator-combination search with a LOCKED, single-use holdout.

The owner asked to try indicator combinations until a backtest looks safe. Done naively that guarantees a false
positive: among ~1,400 combinations some always look good by luck. So the protocol is:
  * the search sees ONLY the first `train_frac` of days (default 70%); the last 30% is a locked holdout
  * ranking rule is fixed here (train Sharpe, subject to drawdown / fee-stress / time-in-market filters); the top-1
    is the only candidate that ever touches the holdout
  * the holdout can be evaluated ONCE per (data window, library): the ledger refuses a second look
  * a NULL experiment reruns the identical search on block-shuffled returns (trends destroyed) to show how good
    the best train Sharpe looks by pure luck; the real best must clearly beat that to mean anything
Conditions are causal (use data up to day t); weights are shifted one day; costs charged on traded fraction.
Tests: tests/unit/test_search.py
"""
from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant.indicators.core import ema, sma
from quant.research.benchmarks import _close_matrix, equity_stats
from quant.research.ledger import Ledger
from quant.research.stats import p_mean_le_zero
from quant.research.trend_lane import one_way_cost_pct

Cond = Callable[[pd.Series], pd.Series]


class HoldoutAlreadyUsed(RuntimeError):
    pass


def _rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(100.0)


def _above_sma(n: int) -> Cond:
    return lambda c: c > sma(c, n)


def _ema_cross(f: int, s: int) -> Cond:
    return lambda c: ema(c, f) > ema(c, s)


def _mom(n: int) -> Cond:
    return lambda c: c / c.shift(n) - 1 > 0


def _chan_upper(n: int) -> Cond:
    return lambda c: c > (c.rolling(n).max() + c.rolling(n).min()) / 2


def _rsi_above(level: float) -> Cond:
    return lambda c: _rsi(c, 14) > level


def _lowvol(c: pd.Series) -> pd.Series:
    r = c.pct_change().rolling(20).std()
    return r < r.rolling(100).median()


def library() -> dict[str, Cond]:
    lib: dict[str, Cond] = {}
    for n in (50, 100, 150, 200):
        lib[f"sma{n}"] = _above_sma(n)
    for f, s in ((20, 50), (50, 100)):
        lib[f"ema{f}>{s}"] = _ema_cross(f, s)
    for n in (14, 28, 56, 90):
        lib[f"mom{n}>0"] = _mom(n)
    for n in (20, 55, 100):
        lib[f"chan{n}_upper"] = _chan_upper(n)
    lib["rsi14>50"] = _rsi_above(50)
    lib["rsi14>55"] = _rsi_above(55)
    lib["lowvol"] = _lowvol
    return lib


def combos(lib: dict[str, Cond], max_k: int = 3) -> list[tuple[str, ...]]:
    names = sorted(lib)
    return [c for k in range(1, max_k + 1) for c in itertools.combinations(names, k)]


def library_hash(lib: dict[str, Cond], max_k: int = 3) -> str:
    return hashlib.sha256(json.dumps([sorted(lib), max_k]).encode()).hexdigest()[:12]


def weights(px: pd.DataFrame, qual: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "equal_weight":
        w = qual.astype(float) / px.shape[1]
    else:                                                    # single_coin: best 28d momentum among qualifying coins
        score = (px / px.shift(28) - 1).where(qual).to_numpy(dtype=float)
        has = ~np.isnan(score).all(axis=1)
        best = np.argmax(np.where(np.isnan(score), -np.inf, score), axis=1)
        w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
        for j, s in enumerate(px.columns):
            w[s] = (has & (best == j)).astype(float)
    return w.shift(1).fillna(0.0)


def returns(px: pd.DataFrame, qual: pd.DataFrame, mode: str, fee_mult: float = 1.0) -> tuple[pd.Series, pd.DataFrame]:
    w = weights(px, qual, mode)
    rets = px.pct_change().fillna(0.0)
    turn = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    return (w * rets).sum(axis=1) - turn * one_way_cost_pct(fee_mult) / 100, w


def _sharpe(r: pd.Series) -> float:
    return float(r.mean() / r.std() * np.sqrt(365)) if len(r) > 2 and r.std() > 0 else -9.0


def _stats(r: pd.Series) -> dict[str, float]:
    return equity_stats((1 + r).cumprod())


@dataclass
class Candidate:
    combo: tuple[str, ...]
    mode: str
    train_sharpe: float
    train_maxdd: float
    train_cagr_x2: float
    time_in_market: float


def search(px: pd.DataFrame, cut: int, lib: dict[str, Cond], max_k: int = 3, max_dd_floor: float = -35.0,
           min_time: float = 0.2) -> tuple[list[Candidate], int]:
    """Evaluate every combination on px.iloc[:cut] ONLY. Returns (eligible candidates best-first, n tried)."""
    base = {name: pd.DataFrame({s: f(px[s]) for s in px.columns}).fillna(False) for name, f in lib.items()}
    out: list[Candidate] = []
    tried = 0
    for combo in combos(lib, max_k):
        qual = base[combo[0]].copy()
        for name in combo[1:]:
            qual &= base[name]
        for mode in ("equal_weight", "single_coin"):
            tried += 1
            r, w = returns(px, qual, mode)
            rt, rx2 = r.iloc[:cut].iloc[100:], returns(px, qual, mode, 2.0)[0].iloc[:cut].iloc[100:]   # skip SMA warm-up
            tim = float((w.iloc[:cut].sum(axis=1) > 0).mean())
            if tim < min_time or rt.std() == 0:
                continue
            st, sx = _stats(rt), _stats(rx2)
            if st["max_dd_pct"] < max_dd_floor or sx["cagr_pct"] <= 0:
                continue
            out.append(Candidate(combo, mode, _sharpe(rt), st["max_dd_pct"], sx["cagr_pct"], tim))
    out.sort(key=lambda c: c.train_sharpe, reverse=True)
    return out, tried


def null_best_sharpes(px: pd.DataFrame, cut: int, lib: dict[str, Cond], n_null: int = 5, block: int = 20,
                      seed: int = 0, max_k: int = 3) -> list[float]:
    """Same search on block-shuffled returns (trend structure destroyed): how good does the BEST look by luck?"""
    rng = np.random.default_rng(seed)
    rets = px.pct_change().fillna(0.0).to_numpy()
    n = len(rets)
    res = []
    for _ in range(n_null):
        starts = rng.integers(0, n - block, n // block + 1)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        fake = pd.DataFrame(px.iloc[0].to_numpy() * np.cumprod(1 + rets[idx], axis=0), index=px.index, columns=px.columns)
        cands, _ = search(fake, cut, lib, max_k)
        res.append(cands[0].train_sharpe if cands else float("nan"))
    return res


def run(daily: dict[str, pd.DataFrame], ledger: Ledger, train_frac: float = 0.7, max_k: int = 3,
        n_null: int = 5, n_boot: int = 5000) -> dict[str, Any]:
    px = _close_matrix(daily)
    cut = int(len(px) * train_frac)
    lib = library()
    lib_id = library_hash(lib, max_k)
    name = f"search_{lib_id}_{px.index[0]:%Y%m%d}_{px.index[-1]:%Y%m%d}"
    prev = [r for r in ledger.rows() if r["name"] == name and r["recorded_at"]]
    if prev:
        raise HoldoutAlreadyUsed(f"holdout for {name} was already evaluated on {prev[0]['recorded_at']} "
                                 f"(verdict {prev[0]['verdict']}). A second look would invalidate it.")
    exp_id = ledger.declare(name, {"train_frac": train_frac, "max_k": max_k, "lib": lib_id, "cut": str(px.index[cut])},
                            "wide combination search, top-1 by train Sharpe, single-use holdout")
    cands, tried = search(px, cut, lib, max_k)
    null = null_best_sharpes(px, cut, lib, n_null, max_k=max_k)
    report: dict[str, Any] = {"name": name, "n_combinations_tried": tried, "n_eligible": len(cands),
                              "train_end": str(px.index[cut - 1].date()), "holdout_start": str(px.index[cut].date()),
                              "null_best_train_sharpe": [round(x, 2) for x in null]}
    if not cands:
        report["verdict"] = "REJECT"
        report["why"] = "no combination passed the train filters (drawdown, fee x2, time in market)"
        ledger.record(exp_id, report, "REJECT")
        return report
    top = cands[0]
    base = {n: pd.DataFrame({s: library()[n](px[s]) for s in px.columns}).fillna(False) for n in top.combo}
    qual = base[top.combo[0]].copy()
    for n in top.combo[1:]:
        qual &= base[n]
    r, _ = returns(px, qual, top.mode)
    rx2, _ = returns(px, qual, top.mode, 2.0)
    ho, hox2 = r.iloc[cut:], rx2.iloc[cut:]
    bh = px.iloc[cut:] / px.iloc[cut] * 0.5
    bh_stats = equity_stats(bh.sum(axis=1))
    st, sx = _stats(ho), _stats(hox2)
    p = p_mean_le_zero(ho.to_numpy(), 10.0, n_boot)
    checks = {"holdout_p<0.05": p < 0.05, "holdout_sharpe>0": _sharpe(ho) > 0,
              "holdout_fees_x2_cagr>0": sx["cagr_pct"] > 0,
              "holdout_maxdd_better_than_buy_and_hold": st["max_dd_pct"] > bh_stats["max_dd_pct"],
              "train_beats_null_95th": top.train_sharpe > float(np.nanpercentile(null, 95))}
    report.update({"chosen": {"combo": list(top.combo), "mode": top.mode, "train_sharpe": round(top.train_sharpe, 2),
                              "train_maxdd": top.train_maxdd, "train_time_in_market": round(top.time_in_market, 2)},
                   "holdout": {"stats": st, "fees_x2": sx, "sharpe": round(_sharpe(ho), 2), "p_mean_le_0": round(p, 4),
                               "days": len(ho), "buy_and_hold": bh_stats},
                   "checks": checks, "verdict": "PROMISING" if all(checks.values()) else "REJECT"})
    ledger.record(exp_id, report, report["verdict"])
    return report


def run_from_h4(h4: dict[str, pd.DataFrame], ledger: Ledger, **kw: Any) -> dict[str, Any]:
    from quant.signals.daily_models import _daily
    return run(_daily(h4), ledger, **kw)
