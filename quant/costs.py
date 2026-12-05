"""Cost model fed by the exchange instead of hardcoded constants.

Fees come from `/api/pairs` (`trade_fee_percent_taker` / `_maker`). Taxes are NOT in that field; they show up in the
`commission` of real fills, which `scripts.check_account` measures (`fee_summary`). Pass the measured effective rate
and the model uses whichever is higher, so a backtest can never be cheaper than what the account actually paid.
Exits are always charged the taker rate (conservative, matches the draft's assumption).
"""
from __future__ import annotations

from quant.signals.trend_breakout import Costs


def fee_pct(pair: dict, role: str, measured_effective_pct: float | None = None) -> float:
    key = {"taker": "trade_fee_percent_taker", "maker": "trade_fee_percent_maker"}[role]
    if key not in pair:
        raise KeyError(f"pair metadata missing {key!r}; refusing to guess a fee (spec 3.5)")
    api = float(pair[key])
    return max(api, float(measured_effective_pct)) if measured_effective_pct is not None else api


def costs_from_pair(pair: dict, *, entry: str = "taker", spread_pct: float = 0.1, slippage_pct: float = 0.05,
                    measured_taker_pct: float | None = None, measured_maker_pct: float | None = None) -> Costs:
    if entry not in ("taker", "maker"):
        raise ValueError(f"entry must be 'taker' or 'maker', got {entry!r}")
    entry_fee = fee_pct(pair, entry, measured_maker_pct if entry == "maker" else measured_taker_pct)
    exit_fee = fee_pct(pair, "taker", measured_taker_pct)
    return Costs(entry_fee_pct=entry_fee, exit_fee_pct=exit_fee, spread_pct=spread_pct, slippage_pct=slippage_pct)
