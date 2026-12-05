"""Position sizing shared by the backtester and the paper/live brokers (one formula, one place).

Two modes:
  fixed_fractional  notional such that a stop-out loses `risk_pct` of equity (incl. estimated round-trip cost).
                    This is the original behaviour; with a wide ATR stop it yields small positions.
  vol_target        notional = equity * target_daily_vol / asset_daily_vol, with asset daily vol estimated
                    from ATR (sigma ~= atr_to_sigma * ATR). Meaningful for DAILY bars only. The stop stays a
                    disaster stop; it no longer determines size.
Both are capped by `max_allocation`, available cash (after entry fee) and must clear `min_order`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MODES = ("fixed_fractional", "vol_target")


@dataclass(frozen=True)
class SizingConfig:
    mode: str = "fixed_fractional"
    risk_pct: float = 0.25            # fixed_fractional: % of equity lost on a stop-out
    target_vol_pct: float = 15.0      # vol_target: annualised portfolio vol contributed by the position
    atr_to_sigma: float = 1.25        # vol_target: sigma ~= 1.25 * ATR(14) for daily crypto bars
    periods_per_year: int = 365
    max_allocation: float = 500_000
    min_order_idr: float = 10_000

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown sizing mode {self.mode!r}; expected one of {MODES}")


def order_notional(cfg: SizingConfig, *, equity: float, cash: float, fill: float, stop: float,
                   atr: float, est_round_trip: float, fee_in: float) -> float:
    """Return the entry notional (IDR) before the min-order check; 0.0 when sizing is impossible.

    est_round_trip and fee_in are fractions (0.004 = 0.4%), not percentages.
    """
    if not (fill > 0 and math.isfinite(fill)):
        return 0.0
    if cfg.mode == "fixed_fractional":
        per_unit = (fill - stop) + fill * est_round_trip
        if per_unit <= 0:
            return 0.0
        raw = (equity * cfg.risk_pct / 100) / per_unit * fill
    else:  # vol_target
        if not (atr > 0 and math.isfinite(atr)):
            return 0.0
        asset_daily_vol = cfg.atr_to_sigma * atr / fill
        target_daily_vol = cfg.target_vol_pct / 100 / math.sqrt(cfg.periods_per_year)
        raw = equity * target_daily_vol / asset_daily_vol
    return max(0.0, min(raw, cfg.max_allocation, cash / (1 + fee_in)))
