"""Paper trading runner — D2 weekly momentum rotation on BTC/ETH (status: PROMISING, UNVALIDATED LIVE).

Order of operations per run (each step is a function so it can be tested alone):
  1. live books for every symbol (validated: spread, crossed book). No valid books => nothing else can run.
  2. synthetic stop against the live bid           <- runs BEFORE any candle work, so bad candles never disable it
  3. drawdown halt enforcement (flatten if configured)
  4. 4H candle refresh + decision-grade validation (stale / malformed / recent gaps => NO daily decision)
  5. once per completed UTC day: evaluate D2 on the last COMPLETE daily bar and act. The decision day must be
     exactly the latest complete day (`is_fresh`); anything older fails closed. Idempotent via last_decision_day.
  6. mark equity, report.
Fees come from /api/pairs (optionally raised by a measured effective rate in config/exchange.yaml).
Strategy params are the pre-declared ones (lookback 28, SMA100, stop 3x daily ATR) — do not tune.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from quant.costs import fee_pct
from quant.data.collectors.historical import backfill, update
from quant.data.collectors.indodax_public import ExchangeError
from quant.data.validators.market import validate_book, validate_for_decision
from quant.database.candle_store import CandleStore
from quant.execution.paper_broker import PaperBroker, PaperConfig
from quant.signals import daily_models
from quant.signals.decision import decide, expected_last_day, is_fresh

SYMBOLS = ["BTCIDR", "ETHIDR"]
WARMUP_DAYS = 260
TF = "240"


@dataclass
class RunReport:
    rc: int = 0
    action: str = "none"
    target: str | None = None
    notes: list[str] = field(default_factory=list)
    books: dict[str, Any] = field(default_factory=dict)


def load_frame(store: CandleStore, sym: str, tf: str) -> pd.DataFrame:
    df = pd.DataFrame(store.load(sym, tf)).rename(columns=str.lower).rename(columns={"time": "open_time"})
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    return df


def build_paper_config(risk: dict, exch: dict, pairs: list[dict]) -> PaperConfig:
    """PaperConfig whose taker fee is read from the exchange (never hardcoded); fails closed if unavailable."""
    pair = next((p for p in pairs if p.get("id") == SYMBOLS[0].lower()), None)
    if pair is None:
        raise ExchangeError(f"{SYMBOLS[0]} not listed in /api/pairs; cannot determine fee")
    measured = (exch.get("fees") or {}).get("measured_taker_effective_pct")
    return PaperConfig(
        initial_equity=risk["initial_capital_idr"], max_allocation=risk["max_active_allocation_idr"],
        risk_pct=risk["risk_per_trade_pct"], max_dd_pct_initial=risk["max_drawdown_pct_of_initial"],
        taker_fee_pct=fee_pct(pair, "taker", measured),
        sizing=risk.get("sizing", "fixed_fractional"), target_vol_pct=risk.get("target_vol_pct", 15.0),
        cooldown_days_after_stop=risk.get("cooldown_days_after_stop", 0),
        flatten_on_halt=risk.get("flatten_on_halt", True))


def fetch_books(client, symbols: list[str], max_spread_pct: float):
    bid, ask, metrics = {}, {}, {}
    for s in symbols:
        b = client.book_ticker(s)
        d = client.depth(s, 20)
        chk = validate_book(b, d, max_spread_pct)
        if not chk.ok:
            raise ExchangeError(f"{s} book invalid: {chk.issues}")
        metrics[s] = chk.metrics
        bid[s], ask[s] = float(b["bidPrice"]), float(b["askPrice"])
    return bid, ask, metrics


def check_stop(broker: PaperBroker, bid: dict[str, float]) -> dict | None:
    pos = broker.position
    if pos and bid[pos["symbol"]] <= pos["stop"]:
        res = broker.sell(bid[pos["symbol"]], "stop")
        broker.event("INFO", f"STOP {res}")
        return res
    return None


def refresh_candles(client, store: CandleStore, symbols: list[str], now: int) -> None:
    for s in symbols:
        hi = store.bounds(s, TF)[1]
        if hi is None or now - hi > 3 * 86400:
            backfill(client, store, s, TF, now - WARMUP_DAYS * 86400, now)
        else:
            update(client, store, s, TF, now)


def validated_frames(store: CandleStore, symbols: list[str], now: int) -> dict[str, pd.DataFrame]:
    """Weekly-rotation frames, but only if every symbol's recent 4H history passes decision-grade validation."""
    h4 = {}
    for s in symbols:
        raw = store.load(s, TF, start=now - WARMUP_DAYS * 86400)
        chk = validate_for_decision(raw, TF, now)
        if not chk.ok:
            raise ExchangeError(f"{s} candles failed validation: {chk.issues}")
        h4[s] = load_frame(store, s, TF)
        h4[s] = h4[s][h4[s]["open_time"] >= now - WARMUP_DAYS * 86400].reset_index(drop=True)
    return daily_models.weekly_rotation(h4)


def daily_decision(broker: PaperBroker, frames: dict[str, pd.DataFrame], bid: dict[str, float],
                   ask: dict[str, float], now: int) -> tuple[str | None, str]:
    pos = broker.position
    target, day, atrs = decide(frames, pos["symbol"] if pos else None)
    if not is_fresh(day, now):
        want = datetime.fromtimestamp(expected_last_day(now), UTC)
        broker.event("WARN", f"stale decision day {datetime.fromtimestamp(day, UTC):%Y-%m-%d}, "
                             f"expected {want:%Y-%m-%d}: no daily decision (fail closed)")
        return target, "stale-data: no decision"
    if broker.state["last_decision_day"] == day:
        return target, "none"
    action = "hold" if pos and target == pos["symbol"] else ("stay in IDR" if not target else "")
    if pos and target != pos["symbol"]:
        r = broker.sell(bid[pos["symbol"]], "rotation_exit")
        action = f"SELL {r['symbol']} pnl {r['pnl']:,.0f} ({r['r']:+.2f}R)" if r else "SELL failed"
        pos = None
    if pos is None and target:
        p = broker.buy(target, ask[target], atrs[target], "rotation_entry", now_ts=now)
        sep = " | " if action else ""
        action += (f"{sep}BUY {target} qty {p['qty']:.8f} @ {p['entry']:,.0f} stop {p['stop']:,.0f}" if p
                   else f"{sep}buy {target} skipped (see paper_events)")
    broker.set_last_decision_day(day)
    broker.event("INFO", f"decision for day {datetime.fromtimestamp(day, UTC):%Y-%m-%d}: target={target} action={action}")
    return target, action


def run_once(*, client, store: CandleStore, broker: PaperBroker, exch_cfg: dict, now: int | None = None) -> RunReport:
    now = int(time.time()) if now is None else now
    rep = RunReport()
    max_spread = exch_cfg["data_quality"]["max_spread_pct"]
    try:  # 1) books: without them there is neither a stop price nor an entry price
        bid, ask, rep.books = fetch_books(client, SYMBOLS, max_spread)
    except ExchangeError as e:
        broker.event("ERROR", f"books unavailable, no action: {e}")
        rep.rc, rep.action = 2, f"NO ACTION — books unavailable: {e}"
        return rep

    stopped = check_stop(broker, bid)                       # 2) stop first
    if stopped:
        rep.action = f"STOP hit: {stopped}"
    halted = broker.enforce_halt(bid)                       # 3) halt
    if halted:
        rep.action = f"HALT flatten: {halted}"

    try:                                                    # 4) candles
        refresh_candles(client, store, SYMBOLS, now)
        frames = validated_frames(store, SYMBOLS, now)
    except ExchangeError as e:
        broker.event("ERROR", f"candle data unusable, stops still active, no daily decision: {e}")
        rep.rc = 2
        rep.action = (rep.action + " | " if rep.action != "none" else "") + f"NO DECISION — {e}"
        rep.target = None
        broker.mark(bid)
        return rep

    rep.target, action = daily_decision(broker, frames, bid, ask, now)   # 5) decision
    if action != "none":
        rep.action = (rep.action + " | " if rep.action != "none" else "") + action
    broker.mark(bid)                                        # 6) mark
    return rep
