"""IndodaxLiveBroker: real spot orders on a small, hard-capped slice of capital.

Purpose:  same interface as PaperBroker (Broker ABC) but fills are real. Built around one rule: NEVER GUESS the
          outcome of an order. Every order is written to a journal BEFORE it is sent; after any doubt we ask the
          exchange (get_order by clientOrderId, myTrades, account balance) and only then update state.
Order style: MARKET (BUY by quote IDR, SELL by quantity). This is deliberate: INDODAX has no native stop, so an
          exit must be a market order the watchdog fires; the cost model for live uses taker fees + slippage.
State:    sqlite (live_state JSON row, live_orders journal, live_events, daily counters). Restart-safe.
Failure:  any gate/limit closed -> entry refused with an event (exits are never blocked by limits);
          ambiguous order -> reconcile; unresolved -> trading halted and owner alerted, nothing re-sent blindly.
Tests:    tests/unit/test_live_broker.py (fake exchange, drills for timeout/duplicate/restart)
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from quant.data.collectors.indodax_public import ExchangeError
from quant.data.collectors.indodax_trade import AmbiguousOrderError, OrderRejected, quantize_down
from quant.execution.base import Broker
from quant.execution.guards import DailyCounters, GateClosed, KillSwitch, LiveLimits, live_gate_status
from quant.portfolio.sizing import SizingConfig, order_notional

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS live_state (id INTEGER PRIMARY KEY CHECK (id = 1), json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS live_orders (
    cid TEXT PRIMARY KEY, ts REAL, symbol TEXT, side TEXT, status TEXT, quote_idr REAL, qty REAL,
    avg_price REAL, fee REAL, detail TEXT);
CREATE TABLE IF NOT EXISTS live_events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, level TEXT, msg TEXT);
"""
ASSET = {"BTCIDR": "BTC", "ETHIDR": "ETH"}


@dataclass(frozen=True)
class LiveConfig:
    limits: LiveLimits = LiveLimits()
    taker_fee_pct: float = 0.3          # replace with the measured effective rate (check_account)
    slippage_pct: float = 0.1
    stop_atr_mult: float = 3.0
    risk_pct: float = 0.25
    sizing: str = "fixed_notional"      # fixed_notional | fixed_fractional | vol_target
    target_vol_pct: float = 15.0
    cooldown_days_after_stop: float = 0
    qty_step: dict[str, str] = None      # type: ignore[assignment]  # e.g. {"BTCIDR": "0.00000001"}
    settle_polls: int = 5
    settle_sleep_s: float = 1.0
    lost_after_s: float = 90.0           # an unknown order that is still not found after this long is 'lost'
    confirm_file: str = "config/LIVE_CONFIRMED"

    def step(self, symbol: str) -> str:
        return (self.qty_step or {}).get(symbol, "0.00000001")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class IndodaxLiveBroker(Broker):
    def __init__(self, db_path: str | Path, trade, read, cfg: LiveConfig = LiveConfig(), *,
                 kill: KillSwitch | None = None, env: dict[str, str] | None = None,
                 notify=None, clock=time.time, sleep=time.sleep):
        self.cfg, self.trade, self.read = cfg, trade, read
        self.kill = kill or KillSwitch()
        self.env, self.notify, self._clock, self._sleep = env, notify, clock, sleep
        self.conn = sqlite3.connect(db_path)
        self.conn.executescript(SCHEMA)
        self.counters = DailyCounters(db_path)
        cap = float(cfg.limits.max_total_notional_idr)
        row = self.conn.execute("SELECT json FROM live_state WHERE id=1").fetchone()
        if row is None:
            self.state: dict[str, Any] = {"cash": cap, "initial_capital": cap, "position": None, "last_decision_day": None,
                                          "peak_equity": cap, "halted": False, "halt_reason": None,
                                          "cooldown_until": 0, "reverted_to_paper": False, "seq": 0,
                                          "created": _now_iso()}
            self._save()
        else:
            self.state = json.loads(row[0])

    # ---------- persistence / alerts ----------
    def _save(self) -> None:
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO live_state (id, json) VALUES (1, ?)", (json.dumps(self.state),))

    def event(self, level: str, msg: str) -> None:
        with self.conn:
            self.conn.execute("INSERT INTO live_events (ts, level, msg) VALUES (?,?,?)", (_now_iso(), level, msg))
        if level in ("CRITICAL", "ERROR") and self.notify:
            try:
                self.notify(f"[{level}] {msg}")
            except Exception:  # an alert failure must never break trading logic
                log.exception("notifier failed")

    def _journal(self, cid: str, **kw: Any) -> None:
        with self.conn:
            if self.conn.execute("SELECT 1 FROM live_orders WHERE cid=?", (cid,)).fetchone() is None:
                self.conn.execute("INSERT INTO live_orders (cid, ts, symbol, side, status) VALUES (?,?,?,?,?)",
                                  (cid, self._clock(), kw.get("symbol"), kw.get("side"), kw.get("status", "intent")))
            for k in ("status", "quote_idr", "qty", "avg_price", "fee", "detail"):
                if k in kw:
                    self.conn.execute(f"UPDATE live_orders SET {k}=? WHERE cid=?", (kw[k], cid))

    def _next_cid(self, tag: str) -> str:
        self.state["seq"] += 1
        self._save()
        return f"q{time.strftime('%y%m%d%H%M%S', time.gmtime(self._clock()))}{tag}{self.state['seq']}"

    def reload(self) -> None:
        """Re-read state written by another process (the watchdog and the daily job share one DB)."""
        row = self.conn.execute("SELECT json FROM live_state WHERE id=1").fetchone()
        if row:
            self.state = json.loads(row[0])

    # ---------- queries ----------
    @property
    def position(self) -> dict | None:
        return self.state["position"]

    def equity(self, bid: dict[str, float]) -> float:
        p = self.position
        if not p:
            return self.state["cash"]
        return self.state["cash"] + p["qty"] * bid.get(p["symbol"], p["entry"])

    def armed(self) -> list[str]:
        """Closed gates (empty = armed)."""
        return live_gate_status(self.env, self.cfg.confirm_file)

    # ---------- exchange reconciliation ----------
    def _find_order(self, symbol: str, cid: str) -> dict | None:
        try:
            return self.read.get_order(symbol, client_order_id=cid)
        except ExchangeError as e:
            if e.code in (-2013, 1112):          # not found / not yet available
                return None
            raise

    def _settle(self, cid: str, symbol: str) -> dict | None:
        """Wait for the order to finish; cancel any remainder; return {'status','executed'} or None if never found."""
        order: dict | None = None
        for _ in range(self.cfg.settle_polls):
            order = self._find_order(symbol, cid)
            if order and order.get("status") in ("FILLED", "CANCELLED", "REJECTED"):
                break
            self._sleep(self.cfg.settle_sleep_s)
        if order is None:
            return None
        if order.get("status") in ("NEW", "PARTIALLY_FILLED"):
            try:
                self.trade.cancel(symbol, client_order_id=cid)
            except (OrderRejected, AmbiguousOrderError) as e:
                self.event("WARN", f"cancel of leftover {cid} failed: {e}")
            order = self._find_order(symbol, cid) or order
        return {"status": order.get("status"), "executed": Decimal(str(order.get("executedQty", "0")))}

    def _fills(self, symbol: str, cid: str, since_s: float) -> dict:
        """Real average price, quantity and commission (fee + tax) from myTrades for this clientOrderId."""
        rows = self.read.my_trades(symbol, int((since_s - 120) * 1000), int((self._clock() + 120) * 1000))
        mine = [r for r in rows if r.get("clientOrderId") == cid]
        qty = sum(Decimal(str(r["qty"])) for r in mine)
        quote = sum(Decimal(str(r["quoteQty"])) for r in mine)
        fee = sum(Decimal(str(r["commission"])) for r in mine if str(r.get("commissionAsset", "idr")).lower() == "idr")
        return {"qty": qty, "quote": quote, "fee": fee, "n": len(mine),
                "avg": float(quote / qty) if qty > 0 else None}

    def _free(self, symbol: str) -> Decimal:
        for b in self.read.account().get("balances", []):
            if str(b.get("asset", "")).upper() == ASSET[symbol]:
                return Decimal(str(b.get("free", "0")))
        return Decimal(0)

    # ---------- entry ----------
    def _entry_refusal(self, symbol: str, now: float) -> str | None:
        lim = self.cfg.limits
        closed = self.armed()
        if closed:
            return "gates closed: " + "; ".join(closed)
        if self.kill.engaged():
            return "kill switch engaged"
        if self.state["reverted_to_paper"]:
            return "live disabled after loss limit (reverted to paper)"
        if self.state["halted"]:
            return f"halted: {self.state['halt_reason']}"
        if self.position is not None:
            return f"position already open ({self.position['symbol']})"
        if now < self.state.get("cooldown_until", 0):
            return "cooldown after stop-out"
        if self.counters.get(now, "entries") >= lim.max_entries_per_day:
            return "max entries per day reached"
        if self.counters.get(now, "orders") >= lim.max_orders_per_day:
            return "max orders per day reached"
        if self.counters.get(now, "loss_idr") >= lim.daily_loss_cap_idr:
            return "daily loss cap reached"
        if symbol not in ASSET:
            return f"symbol {symbol} not supported"
        return None

    def buy(self, symbol: str, ask: float, atr: float, reason: str, now_ts: float | None = None) -> dict | None:
        now = self._clock() if now_ts is None else now_ts
        refusal = self._entry_refusal(symbol, now)
        if refusal:
            self.event("WARN", f"LIVE buy {symbol} refused: {refusal}")
            return None
        c, lim = self.cfg, self.cfg.limits
        fill = ask * (1 + c.slippage_pct / 100)
        stop = fill - c.stop_atr_mult * atr
        if atr <= 0 or stop <= 0:
            self.event("WARN", f"LIVE buy {symbol} refused: invalid ATR/stop")
            return None
        rt = 2 * c.taker_fee_pct / 100 + 2 * c.slippage_pct / 100
        if c.sizing == "fixed_notional":
            # With ~Rp50k of marked capital, risk-based sizing (0.25% risk) yields orders far below the exchange minimum.
            # The loss per stop is then notional x stop distance (~9% for 3xATR), bounded by the daily loss cap instead.
            sized = float(lim.max_order_idr)
        else:
            sized = order_notional(SizingConfig(c.sizing, c.risk_pct, c.target_vol_pct, max_allocation=lim.max_order_idr,
                                                min_order_idr=lim.min_order_idr),
                                   equity=self.state["cash"], cash=self.state["cash"], fill=fill, stop=stop, atr=atr,
                                   est_round_trip=rt, fee_in=c.taker_fee_pct / 100)
        quote = int(min(sized, lim.max_order_idr, self.state["cash"] / (1 + c.taker_fee_pct / 100)))
        if quote < lim.min_order_idr:
            self.event("INFO", f"LIVE buy {symbol} skipped: sized {quote:,} IDR below minimum {lim.min_order_idr:,}")
            return None

        cid = self._next_cid("b")
        self._journal(cid, symbol=symbol, side="BUY", status="intent", quote_idr=quote)   # write-ahead
        self.counters.add(now, "orders")
        self.counters.add(now, "entries")
        try:
            self.trade.buy_market_quote(symbol, quote, cid)
        except OrderRejected as e:
            self._journal(cid, status="rejected", detail=str(e))
            self.event("ERROR", f"LIVE buy rejected by exchange: {e}")
            return None
        except AmbiguousOrderError as e:
            self._journal(cid, status="unknown", detail=str(e))
            self.event("CRITICAL", f"LIVE buy {cid} outcome unknown ({e}); reconciling")
        res = self._settle(cid, symbol)
        if res is None:
            self._halt(f"buy {cid} could not be confirmed; owner must check the account", pending=cid)
            return None
        if res["executed"] <= 0:
            self._journal(cid, status=res["status"].lower() if res["status"] else "none", detail="nothing executed")
            self.event("WARN", f"LIVE buy {cid} executed nothing ({res['status']})")
            return None
        fl = self._fills(symbol, cid, now)
        qty = fl["qty"] if fl["qty"] > 0 else res["executed"]
        avg = fl["avg"] or fill
        fee = float(fl["fee"]) if fl["n"] else quote * c.taker_fee_pct / 100
        spent = float(fl["quote"]) if fl["n"] else float(quote)
        real_stop = avg - c.stop_atr_mult * atr
        self.state["cash"] -= spent + fee
        self.state["position"] = {"symbol": symbol, "qty": float(qty), "entry": avg, "stop": real_stop,
                                  "init_stop": real_stop, "cost_basis": spent + fee,
                                  "risk_idr": float(qty) * (avg - real_stop) + spent * rt,
                                  "opened": _now_iso(), "entry_cid": cid, "fills_confirmed": bool(fl["n"])}
        self._save()
        self._journal(cid, status="filled", qty=float(qty), avg_price=avg, fee=fee)
        slip_pct = (avg / ask - 1) * 100
        self.event("INFO", f"LIVE BUY {symbol} qty={qty} avg={avg:,.0f} spent={spent:,.0f} fee={fee:,.0f} "
                           f"slippage={slip_pct:.3f}% reason={reason}")
        return self.position

    # ---------- exit ----------
    def sell(self, bid: float, reason: str, now_ts: float | None = None) -> dict | None:
        p = self.position
        if p is None:
            return None
        now = self._clock() if now_ts is None else now_ts
        sym = p["symbol"]
        # exits are NEVER blocked by gates, limits or the kill switch: being unable to sell is the real risk
        free = self._free(sym)
        qty = quantize_down(min(Decimal(str(p["qty"])), free), self.cfg.step(sym))
        if qty <= 0:
            self._halt(f"sell {sym}: exchange balance {free} cannot cover the recorded position {p['qty']}")
            return None
        cid = self._next_cid("s")
        self._journal(cid, symbol=sym, side="SELL", status="intent", qty=float(qty))
        self.counters.add(now, "orders")
        try:
            self.trade.sell_market(sym, qty, cid, ref_price_idr=bid)
        except OrderRejected as e:
            self._journal(cid, status="rejected", detail=str(e))
            self.event("CRITICAL", f"LIVE sell rejected: {e} — position still open")
            return None
        except AmbiguousOrderError as e:
            self._journal(cid, status="unknown", detail=str(e))
            self.event("CRITICAL", f"LIVE sell {cid} outcome unknown ({e}); reconciling")
        res = self._settle(cid, sym)
        if res is None:
            self._halt(f"sell {cid} could not be confirmed; position may be open or closed", pending=cid)
            return None
        if res["executed"] <= 0:
            self._journal(cid, status="none", detail="nothing executed")
            self.event("CRITICAL", f"LIVE sell {cid} executed nothing ({res['status']}); position still open")
            return None
        fl = self._fills(sym, cid, now)
        sold = fl["qty"] if fl["qty"] > 0 else res["executed"]
        proceeds = float(fl["quote"]) if fl["n"] else float(sold) * bid * (1 - self.cfg.slippage_pct / 100)
        fee = float(fl["fee"]) if fl["n"] else proceeds * self.cfg.taker_fee_pct / 100
        frac = min(1.0, float(sold) / p["qty"])
        basis = p["cost_basis"] * frac
        pnl = proceeds - fee - basis
        self.state["cash"] += proceeds - fee
        if frac >= 0.999:
            self.state["position"] = None
        else:                                   # partial exit: keep the remainder, the watchdog will sell it
            p["qty"] -= float(sold)
            p["cost_basis"] -= basis
            self.event("CRITICAL", f"LIVE sell only partly filled ({sold} of {p['qty'] + float(sold)}); remainder kept")
        if reason == "stop" and self.cfg.cooldown_days_after_stop > 0:
            self.state["cooldown_until"] = now + self.cfg.cooldown_days_after_stop * 86400
        if pnl < 0:
            self.counters.add(now, "loss_idr", -pnl)
        self._save()
        self._journal(cid, status="filled", qty=float(sold), avg_price=proceeds / float(sold), fee=fee)
        r = pnl / p["risk_idr"] if p.get("risk_idr") else 0.0
        self.event("INFO", f"LIVE SELL {sym} qty={sold} proceeds={proceeds:,.0f} fee={fee:,.0f} pnl={pnl:,.0f} "
                           f"R={r:.2f} reason={reason}")
        self._check_loss_limit()
        return {"symbol": sym, "pnl": pnl, "r": r, "reason": reason}

    # ---------- risk ----------
    def _halt(self, why: str, pending: str | None = None) -> None:
        self.state["halted"], self.state["halt_reason"] = True, why
        if pending:
            self.state["pending_unknown"] = pending
        self._save()
        self.event("CRITICAL", f"LIVE HALT: {why}")

    def _check_loss_limit(self) -> None:
        loss_pct = (1 - self.state["cash"] / self.state["initial_capital"]) * 100 if self.position is None else 0.0
        if loss_pct >= self.cfg.limits.stop_trading_loss_pct and not self.state["reverted_to_paper"]:
            self.state["reverted_to_paper"] = True
            self._save()
            self.event("CRITICAL", f"cumulative loss {loss_pct:.1f}% of marked capital: live trading disabled, back to paper")

    def mark(self, bid: dict[str, float]) -> float:
        eq = self.equity(bid)
        self.state["peak_equity"] = max(self.state["peak_equity"], eq)
        self._save()
        return eq

    def enforce_halt(self, bid: dict[str, float]) -> dict | None:
        """Kill switch or halt with an open position: flatten it (exits are always allowed)."""
        p = self.position
        if not p or p["symbol"] not in bid:
            return None
        if self.kill.engaged() or (self.state["halted"] and not self.state.get("pending_unknown")):
            res = self.sell(bid[p["symbol"]], "halt_flatten")
            if res:
                self.event("CRITICAL", f"halt/kill: position flattened {res}")
            return res
        return None

    def set_last_decision_day(self, day_ts: int) -> None:
        self.state["last_decision_day"] = day_ts
        self._save()

    # ---------- recovery / reconciliation ----------
    def recover(self) -> list[str]:
        """Run at startup and every watchdog cycle. Resolves 'unknown' orders and checks balances. Returns issues."""
        issues: list[str] = []
        now = self._clock()
        for cid, sym, _side, ts in self.conn.execute(
                "SELECT cid, symbol, side, ts FROM live_orders WHERE status IN ('intent','unknown')").fetchall():
            o = self._find_order(sym, cid)
            if o is None:
                if now - ts >= self.cfg.lost_after_s:
                    self._journal(cid, status="lost", detail="never appeared on the exchange")
                    self.event("WARN", f"order {cid} never appeared on the exchange; marked lost")
                else:
                    issues.append(f"order {cid} still unconfirmed")
                continue
            if o.get("status") in ("NEW", "PARTIALLY_FILLED"):
                self.trade.cancel(sym, client_order_id=cid)
            if Decimal(str(o.get("executedQty", "0"))) > 0:
                issues.append(f"order {cid} executed on the exchange but is not in state: OWNER MUST RECONCILE")
                self._journal(cid, status="executed_unrecorded")
            else:
                self._journal(cid, status=str(o.get("status", "none")).lower())
        if self.position:
            sym = self.position["symbol"]
            free = self._free(sym)
            if free + Decimal("1e-8") < Decimal(str(self.position["qty"])) * Decimal("0.99"):
                issues.append(f"balance {free} {ASSET[sym]} is below the recorded position {self.position['qty']}")
        if issues:
            self._halt("; ".join(issues))
        elif self.state["halted"] and self.state.get("pending_unknown") and not issues:
            pass                                  # stays halted until the owner clears it (see clear_halt)
        return issues

    def clear_halt(self) -> None:
        """Owner action after manually checking the exchange."""
        self.state["halted"], self.state["halt_reason"] = False, None
        self.state.pop("pending_unknown", None)
        self._save()
        self.event("INFO", "halt cleared by owner")


__all__ = ["IndodaxLiveBroker", "LiveConfig", "GateClosed"]
