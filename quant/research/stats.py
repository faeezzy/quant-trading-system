"""Statistics that do not flatter the result.

The draft bootstrapped trade R-multiples as if they were independent. Weekly-rotation trades are sequential and
share market regimes, so they are positively autocorrelated and an i.i.d. bootstrap understates uncertainty.
`p_mean_le_zero(..., mean_block=b)` uses the stationary bootstrap (Politis & Romano 1994): resample blocks of random
length with mean `b`. b=1 reproduces the i.i.d. result, so reports can show how fast the p-value decays with b.
`sidak_adjust` corrects a p-value for the number of variants tried (see quant.research.ledger).
"""
from __future__ import annotations

import numpy as np


def stationary_bootstrap_means(x: np.ndarray, n_boot: int = 20000, mean_block: float = 1.0, seed: int = 0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        raise ValueError("empty sample")
    if mean_block < 1:
        raise ValueError("mean_block must be >= 1")
    rng = np.random.default_rng(seed)
    p_new = 1.0 / mean_block
    idx = rng.integers(0, n, n_boot)
    total = x[idx].copy()
    for _ in range(1, n):
        restart = rng.random(n_boot) < p_new
        idx = np.where(restart, rng.integers(0, n, n_boot), (idx + 1) % n)
        total += x[idx]
    return total / n


def p_mean_le_zero(x: np.ndarray, mean_block: float = 1.0, n_boot: int = 20000, seed: int = 0) -> float:
    """Bootstrap P(mean <= 0). Small = the positive mean is unlikely to be a resampling accident."""
    return float((stationary_bootstrap_means(x, n_boot, mean_block, seed) <= 0).mean())


def sidak_adjust(p: float, n_trials: int) -> float:
    """Probability of seeing at least one p this small among n_trials independent tries."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    return float(1 - (1 - p) ** n_trials)


def autocorr1(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) < 3 or np.std(x) == 0:
        return 0.0
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def robustness(r: np.ndarray, years: np.ndarray, n_trials: int, blocks: tuple[float, ...] = (1.0, 4.0, 8.0),
               n_boot: int = 20000, seed: int = 0) -> dict:
    """Trade-level robustness: mean R, dependence, block-bootstrap p-values, trial-adjusted p, concentration, years."""
    r = np.asarray(r, dtype=float)
    if len(r) == 0:
        return {"n": 0}
    srt = np.sort(r)
    p_by_block = {f"b{b:g}": round(p_mean_le_zero(r, b, n_boot, seed), 4) for b in blocks}
    worst = max(p_by_block.values())
    uy = np.unique(years)
    per_year = {int(y): round(float(r[years == y].mean()), 3) for y in uy}
    return {
        "n": int(len(r)),
        "expR": round(float(r.mean()), 3),
        "autocorr_lag1": round(autocorr1(r), 3),
        "p_mean_le0_by_block": p_by_block,
        "p_worst_block": worst,
        "p_adj_sidak": round(sidak_adjust(worst, n_trials), 4),
        "n_trials": n_trials,
        "expR_wo_top1": round(float(srt[:-1].mean()), 3) if len(r) > 1 else None,
        "expR_wo_top3": round(float(srt[:-3].mean()), 3) if len(r) > 3 else None,
        "years_positive": f"{sum(v > 0 for v in per_year.values())}/{len(per_year)}",
        "per_year_expR": per_year,
    }
