"""Paper broker — simulated spot execution with persistent state (spec 12.5). NEVER touches private APIs.

Purpose:  hold paper cash/positions in SQLite, simulate fills against LIVE best bid/ask with fees and
          slippage, enforce spec risk sizing, persist every action so a restart never loses or
          duplicates a position (spec 10.N, 19.9–19.12).
Inputs:   live book (bid/ask) supplied by caller; config dict (risk.yaml + paper section).
Outputs:  tables paper_state (single row, JSON), paper_trades, paper_events.
Fill model (conservative): BUY at ask*(1+slippage) + taker fee; SELL at bid*(1-slippage) - taker fee.
Stop:     synthetic, checked by the caller against live bid. It is a LOCAL stop, not an exchange order.
Failure:  any DB error propagates; caller must stop (no trading without reliable persistent state).
Tests:    tests/unit/test_paper_broker.py
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quant.execution.base import Broker
from quant.portfolio.sizing import SizingConfig, order_notional

SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_state (id INTEGER PRIMARY KEY CHECK (id = 1), json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS paper_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, side TEXT, ts TEXT, price REAL, qty REAL,
    notional REAL, fee REAL, reason TEXT, pnl REAL, r REAL);
CREATE TABLE IF NOT EXISTS paper_events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, level TEXT, msg TEXT);
"""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class PaperConfig:
    initial_equity: float = 1_000_000
    max_allocation: float = 500_000
    risk_pct: float = 0.25
    min_order_idr: float = 10_000
    taker_fee_pct: float = 0.2
    slippage_pct: float = 0.05
    stop_atr_mult: float = 3.0
    max_dd_pct_initial: float = 5.0
    sizing: str = "fixed_fractional"     # see quant.portfolio.sizing
    target_vol_pct: float = 15.0
    cooldown_days_after_stop: float = 0  # block NEW entries this long after a stop-out (0 = off)
    flatten_on_halt: bool = True         # drawdown halt also closes the open position (see enforce_halt)


class PaperBroker(Broker):
    def __init__(self, db_path: str | Path, cfg: PaperConfig = PaperConfig()):
        self.cfg = cfg
        self.conn = sqlite3.connect(db_path)
        self.conn.executescript(SCHEMA)
        row = self.conn.execute("SELECT json FROM paper_state WHERE id=1").fetchone()
        if row is None:
            self.state: dict[str, Any] = {"cash": cfg.initial_equity, "position": None, "last_decision_day": None,
                          "peak_equity": cfg.initial_equity, "halted": False, "cooldown_until": 0,
                          "created": now_iso()}
            self._save()
        else:
            self.state = json.loads(row[0])

    # ---------- persistence ----------
    def _save(self) -> None:
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO paper_state (id, json) VALUES (1, ?)", (json.dumps(self.state),))

    def event(self, level: str, msg: str) -> None:
        with self.conn:
            self.conn.execute("INSERT INTO paper_events (ts, level, msg) VALUES (?,?,?)", (now_iso(), level, msg))

    def reload(self) -> None:
        """Re-read state written by another process (the watchdog and the daily job share one DB)."""
        row = self.conn.execute("SELECT json FROM paper_state WHERE id=1").fetchone()
        if row:
            self.state = json.loads(row[0])

    # ---------- queries ----------
    @property
    def position(self) -> dict | None:
        return self.state["position"]

    def equity(self, bid: dict[str, float]) -> float:
        p = self.position
        return self.state["cash"] + (p["qty"] * bid[p["symbol"]] if p and p["symbol"] in bid else
                                     (p["qty"] * p["entry"] if p else 0.0))

    # ---------- actions ----------
    def buy(self, symbol: str, ask: float, atr: float, reason: str, now_ts: float | None = None) -> dict | None:
        if self.position is not None:
            self.event("WARN", f"buy {symbol} refused: position already open ({self.position['symbol']})")
            return None
        if self.state["halted"]:
            self.event("WARN", f"buy {symbol} refused: halted (max drawdown) — owner must reset")
            return None
        now = time.time() if now_ts is None else now_ts
        if now < self.state.get("cooldown_until", 0):
            self.event("INFO", f"buy {symbol} refused: cooldown after stop-out until {self.state['cooldown_until']}")
            return None
        c = self.cfg
        fill = ask * (1 + c.slippage_pct / 100)
        stop = fill - c.stop_atr_mult * atr
        if stop <= 0 or atr <= 0:
            self.event("WARN", f"buy {symbol} refused: invalid stop/ATR"); return None
        rt = 2 * c.taker_fee_pct / 100 + 2 * c.slippage_pct / 100
        notional = order_notional(
            SizingConfig(c.sizing, c.risk_pct, c.target_vol_pct, max_allocation=c.max_allocation, min_order_idr=c.min_order_idr),
            equity=self.state["cash"], cash=self.state["cash"], fill=fill, stop=stop, atr=atr,
            est_round_trip=rt, fee_in=c.taker_fee_pct / 100)
        if notional < c.min_order_idr:
            self.event("INFO", f"buy {symbol} skipped: notional {notional:,.0f} < min order {c.min_order_idr:,.0f}")
            return None
        qty = notional / fill
        fee = notional * c.taker_fee_pct / 100
        self.state["cash"] -= notional + fee
        self.state["position"] = {"symbol": symbol, "qty": qty, "entry": fill, "stop": stop, "init_stop": stop,
                                  "cost_basis": notional + fee, "risk_idr": qty * (fill - stop) + notional * rt,
                                  "opened": now_iso()}
        self._save()
        with self.conn:
            self.conn.execute("INSERT INTO paper_trades (symbol, side, ts, price, qty, notional, fee, reason) "
                              "VALUES (?,?,?,?,?,?,?,?)", (symbol, "BUY", now_iso(), fill, qty, notional, fee, reason))
        return self.position

    def sell(self, bid: float, reason: str, now_ts: float | None = None) -> dict | None:
        p = self.position
        if p is None:
            return None
        c = self.cfg
        if reason == "stop" and c.cooldown_days_after_stop > 0:
            now = time.time() if now_ts is None else now_ts
            self.state["cooldown_until"] = now + c.cooldown_days_after_stop * 86400
        fill = bid * (1 - c.slippage_pct / 100)
        proceeds = p["qty"] * fill
        fee = proceeds * c.taker_fee_pct / 100
        pnl = proceeds - fee - p["cost_basis"]
        self.state["cash"] += proceeds - fee
        self.state["position"] = None
        self._save()
        with self.conn:
            self.conn.execute("INSERT INTO paper_trades (symbol, side, ts, price, qty, notional, fee, reason, pnl, r) "
                              "VALUES (?,?,?,?,?,?,?,?,?,?)",
                              (p["symbol"], "SELL", now_iso(), fill, p["qty"], proceeds, fee, reason, pnl, pnl / p["risk_idr"]))
        return {"symbol": p["symbol"], "pnl": pnl, "r": pnl / p["risk_idr"], "reason": reason}

    def mark(self, bid: dict[str, float]) -> float:
        eq = self.equity(bid)
        self.state["peak_equity"] = max(self.state["peak_equity"], eq)
        if not self.state["halted"] and self.state["peak_equity"] - eq >= self.cfg.max_dd_pct_initial / 100 * self.cfg.initial_equity:
            self.state["halted"] = True
            self.event("CRITICAL", f"max drawdown breached (equity {eq:,.0f}); new entries halted until owner reset")
        self._save()
        return eq

    def enforce_halt(self, bid: dict[str, float]) -> dict | None:
        """If the drawdown halt is active and flatten_on_halt is set, close the open position at the bid.

        `mark` only blocks new entries; without this the position that caused the drawdown keeps running."""
        p = self.position
        if not (self.state["halted"] and self.cfg.flatten_on_halt and p and p["symbol"] in bid):
            return None
        res = self.sell(bid[p["symbol"]], "halt_flatten")
        self.event("CRITICAL", f"halt: position flattened {res}")
        return res

    def set_last_decision_day(self, day_ts: int) -> None:
        self.state["last_decision_day"] = day_ts
        self._save()
