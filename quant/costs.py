"""Cost model fed by the exchange instead of hardcoded constants.

Fees come from `/api/pairs` (`trade_fee_percent_taker` / `_maker`). Taxes are NOT in that field; they show up in the
`commission` of real fills, which `scripts.check_account` measures (`fee_summary`). Pass the measured effective rate
and the model uses whichever is higher, so a backtest can never be cheaper than what the account actually paid.
Exits are always charged the taker rate (conservative, matches the draft's assumption).
"""
from __future__ import annotations

from dataclasses import replace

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


# --- Research defaults (documented ASSUMPTIONS used when no live pair metadata is available) ---------------------
# Core pairs: 0.2% taker / 0.1% maker fee, 0.1% spread, 0.05% slippage per side. Alts: wider spread/slippage until measured.
RESEARCH_TAKER = Costs(entry_fee_pct=0.2, exit_fee_pct=0.2, spread_pct=0.1, slippage_pct=0.05)
RESEARCH_MAKER = Costs(entry_fee_pct=0.1, exit_fee_pct=0.2, spread_pct=0.1, slippage_pct=0.05)
RESEARCH_ALT_TAKER = replace(RESEARCH_TAKER, spread_pct=0.3, slippage_pct=0.1)
RESEARCH_ALT_MAKER = replace(RESEARCH_MAKER, spread_pct=0.3, slippage_pct=0.1)
CORE = frozenset({"BTCIDR", "ETHIDR"})


def research_costs(entry: str, symbol: str) -> Costs:
    """Cost assumptions for backtests (entry 'taker'|'maker'; core pairs vs alts)."""
    if symbol in CORE:
        return RESEARCH_MAKER if entry == "maker" else RESEARCH_TAKER
    return RESEARCH_ALT_MAKER if entry == "maker" else RESEARCH_ALT_TAKER


def scale_costs(c: Costs, fee: float = 1.0, slippage: float = 1.0, spread: float = 1.0) -> Costs:
    """Stress a cost model (e.g. fees x2). Fees, spread and slippage scale independently."""
    return Costs(entry_fee_pct=c.entry_fee_pct * fee, exit_fee_pct=c.exit_fee_pct * fee,
                 spread_pct=c.spread_pct * spread, slippage_pct=c.slippage_pct * slippage)
