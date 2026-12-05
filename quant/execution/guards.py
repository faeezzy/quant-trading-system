"""Live-trading safety gates: three-key arming, kill switch, daily order/loss limits.

Purpose:  every one of these must say "yes" before a real order leaves the machine.
Gates (all three, no shortcuts):
  1. env TRADING_MODE=live
  2. env IS_PRODUCTION_INSTANCE=true      (so a laptop clone with a copied .env cannot trade)
  3. confirmation file containing the exact phrase below, created by the OWNER by hand
Kill switch: the existence of the KILL file (or `halted` in broker state) blocks NEW entries; exits stay allowed
  because refusing to sell is the dangerous direction.
Tests:    tests/unit/test_live_guards.py
"""
from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

CONFIRM_PHRASE = "I-ACCEPT-REAL-MONEY-RISK"


class GateClosed(RuntimeError):
    """Live trading is not armed (or a limit was hit). The message says which gate."""


def live_gate_status(env: dict[str, str] | None = None, confirm_file: str | Path = "config/LIVE_CONFIRMED") -> list[str]:
    """Returns the list of CLOSED gates (empty list = armed)."""
    e = os.environ if env is None else env
    closed = []
    if e.get("TRADING_MODE", "paper").lower() != "live":
        closed.append("TRADING_MODE is not 'live'")
    if e.get("IS_PRODUCTION_INSTANCE", "false").lower() != "true":
        closed.append("IS_PRODUCTION_INSTANCE is not 'true'")
    p = Path(confirm_file)
    try:
        ok = p.is_file() and p.read_text().strip() == CONFIRM_PHRASE
    except OSError:
        ok = False
    if not ok:
        closed.append(f"confirmation file {p} missing or wrong phrase")
    return closed


def require_live(env: dict[str, str] | None = None, confirm_file: str | Path = "config/LIVE_CONFIRMED") -> None:
    closed = live_gate_status(env, confirm_file)
    if closed:
        raise GateClosed("live trading not armed: " + "; ".join(closed))


class KillSwitch:
    def __init__(self, path: str | Path = "config/KILL"):
        self.path = Path(path)

    def engaged(self) -> bool:
        return self.path.exists()

    def engage(self, reason: str = "") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(f"{int(time.time())} {reason}\n")


@dataclass(frozen=True)
class LiveLimits:
    max_order_idr: int = 50_000             # per order
    max_total_notional_idr: int = 50_000    # marked capital: never hold more than this
    max_orders_per_day: int = 4             # entry + exit + one retry each
    max_entries_per_day: int = 1
    daily_loss_cap_idr: int = 5_000
    stop_trading_loss_pct: float = 30.0     # cumulative loss vs marked capital -> back to paper
    min_order_idr: int = 10_000


class DailyCounters:
    """Persisted per-UTC-day counters, so a restart cannot reset the limits."""

    def __init__(self, db_path: str | Path):
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("CREATE TABLE IF NOT EXISTS live_counters (day TEXT, key TEXT, val REAL, "
                          "PRIMARY KEY (day, key))")
        self.conn.commit()

    @staticmethod
    def day(now: float) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(now))

    def get(self, now: float, key: str) -> float:
        r = self.conn.execute("SELECT val FROM live_counters WHERE day=? AND key=?", (self.day(now), key)).fetchone()
        return float(r[0]) if r else 0.0

    def add(self, now: float, key: str, amount: float = 1.0) -> float:
        with self.conn:
            self.conn.execute("INSERT INTO live_counters (day, key, val) VALUES (?,?,?) "
                              "ON CONFLICT(day, key) DO UPDATE SET val = val + excluded.val",
                              (self.day(now), key, amount))
        return self.get(now, key)
