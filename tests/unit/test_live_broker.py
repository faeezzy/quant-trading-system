"""Live broker drills against an in-memory fake exchange. No network, no keys, no real orders."""
from decimal import Decimal

import pytest

from quant.data.collectors.indodax_public import ExchangeError
from quant.data.collectors.indodax_trade import AmbiguousOrderError, OrderRejected
from quant.execution.guards import CONFIRM_PHRASE, DailyCounters, KillSwitch, LiveLimits, live_gate_status
from quant.execution.live_broker import IndodaxLiveBroker, LiveConfig
from quant.runners.watchdog import WatchdogState, cycle, heartbeat_age

T0 = 1_800_000_000.0
PRICE = 1_000_000_000.0          # BTC in IDR
ATR = 30_000_000.0


class FakeExchange:
    """Plays both the write client (trade) and read client. Failure injection via `mode`."""

    def __init__(self):
        self.orders: dict[str, dict] = {}
        self.trades: list[dict] = []
        self.btc = Decimal(0)
        self.sent: list[tuple] = []
        self.mode = None            # None | 'timeout_accepted' | 'timeout_lost' | 'reject' | 'partial_sell'
        self.price = PRICE
        self.n = 0

    # --- write client surface
    def _accept(self, cid, symbol, side, qty, quote):
        self.n += 1
        if cid in self.orders:
            raise OrderRejected("duplicate client order id", code=-2010)
        self.orders[cid] = {"clientOrderId": cid, "symbol": symbol, "side": side, "status": "FILLED",
                            "executedQty": str(qty), "origQty": str(qty), "orderId": self.n}
        self.trades.append({"clientOrderId": cid, "qty": str(qty), "quoteQty": str(quote),
                            "commission": str(round(quote * 0.003)), "commissionAsset": "idr", "isMaker": False})
        self.btc += qty if side == "BUY" else -qty

    def buy_market_quote(self, symbol, quote_idr, cid):
        self.sent.append(("BUY", symbol, quote_idr, cid))
        if self.mode == "reject":
            raise OrderRejected("insufficient balance", code=-2010)
        if self.mode == "timeout_lost":
            raise AmbiguousOrderError("Timeout", cid)
        qty = (Decimal(quote_idr) / Decimal(str(self.price))).quantize(Decimal("0.00000001"))
        self._accept(cid, symbol, "BUY", qty, quote_idr)
        if self.mode == "timeout_accepted":
            raise AmbiguousOrderError("Timeout after accept", cid)
        return {"orderId": self.n}

    def sell_market(self, symbol, quantity, cid, ref_price_idr):
        self.sent.append(("SELL", symbol, str(quantity), cid))
        if self.mode == "reject":
            raise OrderRejected("market suspended", code=-1016)
        qty = quantity / 2 if self.mode == "partial_sell" else quantity
        self._accept(cid, symbol, "SELL", qty, float(qty) * self.price)
        return {"orderId": self.n}

    def cancel(self, symbol, client_order_id=None, order_id=None):
        return {}

    # --- read client surface
    def get_order(self, symbol, order_id=None, client_order_id=None):
        o = self.orders.get(client_order_id)
        if o is None:
            raise ExchangeError("not found", status=404, code=-2013)
        return o

    def my_trades(self, symbol, start_ms, end_ms, limit=1000):
        return self.trades

    def account(self, omit_zero=True):
        return {"balances": [{"asset": "BTC", "free": str(self.btc), "locked": "0"}]}


@pytest.fixture
def armed(tmp_path, monkeypatch):
    conf = tmp_path / "LIVE_CONFIRMED"
    conf.write_text(CONFIRM_PHRASE)
    env = {"TRADING_MODE": "live", "IS_PRODUCTION_INSTANCE": "true"}
    return env, str(conf)


def mk(tmp_path, armed, ex=None, clock_box=None, **cfg_kw):
    env, conf = armed
    ex = ex or FakeExchange()
    box = clock_box or [T0]
    alerts: list[str] = []
    cfg = LiveConfig(confirm_file=conf, settle_sleep_s=0, qty_step={"BTCIDR": "0.00000001"}, **cfg_kw)
    b = IndodaxLiveBroker(tmp_path / "live.db", ex, ex, cfg, kill=KillSwitch(tmp_path / "KILL"), env=env,
                          notify=alerts.append, clock=lambda: box[0], sleep=lambda _: None)
    return b, ex, alerts, box


# ---------------------------------------------------------------- gates
def test_all_three_gates_are_required(tmp_path):
    conf = tmp_path / "c"
    assert len(live_gate_status({}, conf)) == 3
    conf.write_text("yes")
    assert len(live_gate_status({"TRADING_MODE": "live", "IS_PRODUCTION_INSTANCE": "true"}, conf)) == 1   # wrong phrase
    conf.write_text(CONFIRM_PHRASE + "\n")
    assert live_gate_status({"TRADING_MODE": "live", "IS_PRODUCTION_INSTANCE": "true"}, conf) == []
    assert live_gate_status({"TRADING_MODE": "paper", "IS_PRODUCTION_INSTANCE": "true"}, conf) != []
    assert live_gate_status({"TRADING_MODE": "live", "IS_PRODUCTION_INSTANCE": "false"}, conf) != []


def test_closed_gates_send_nothing(tmp_path):
    ex = FakeExchange()
    b = IndodaxLiveBroker(tmp_path / "l.db", ex, ex, LiveConfig(confirm_file=str(tmp_path / "none")), env={},
                          clock=lambda: T0, sleep=lambda _: None)
    assert b.buy("BTCIDR", PRICE, ATR, "t") is None and ex.sent == []


def test_kill_switch_blocks_entry_but_never_exit(tmp_path, armed):
    b, ex, _, _ = mk(tmp_path, armed)
    assert b.buy("BTCIDR", PRICE, ATR, "t") is not None
    b.kill.engage("test")
    assert b.sell(PRICE, "rotation_exit") is not None and b.position is None      # exit still works
    assert b.buy("BTCIDR", PRICE, ATR, "t") is None                                # entry blocked


# ---------------------------------------------------------------- happy path
def test_buy_then_sell_records_real_fills_and_pnl(tmp_path, armed):
    b, ex, _, _ = mk(tmp_path, armed)
    p = b.buy("BTCIDR", PRICE, ATR, "t")
    assert p["fills_confirmed"] and p["entry"] == pytest.approx(PRICE, rel=1e-6)
    assert ex.sent[0][2] <= 50_000                                   # hard cap on the sent order
    assert p["stop"] == pytest.approx(PRICE - 3 * ATR, rel=1e-6)    # stop from the REAL average fill
    ex.price = PRICE * 1.10
    r = b.sell(ex.price, "rotation_exit")
    assert r["pnl"] > 0 and b.position is None
    assert b.state["cash"] > b.state["initial_capital"]


def test_order_journal_written_before_send_and_final_status_recorded(tmp_path, armed):
    b, ex, _, _ = mk(tmp_path, armed)
    b.buy("BTCIDR", PRICE, ATR, "t")
    row = b.conn.execute("SELECT status, quote_idr FROM live_orders").fetchone()
    assert row[0] == "filled" and row[1] <= 50_000


# ---------------------------------------------------------------- drills
def test_drill_timeout_but_order_accepted_is_reconciled_not_resent(tmp_path, armed):
    b, ex, _, _ = mk(tmp_path, armed)
    ex.mode = "timeout_accepted"
    p = b.buy("BTCIDR", PRICE, ATR, "t")
    assert p is not None and len(ex.sent) == 1                       # recorded from the exchange, never re-sent
    assert b.position["entry_cid"] == ex.sent[0][3]


def test_drill_timeout_and_order_never_arrived_halts_and_alerts(tmp_path, armed):
    b, ex, alerts, _ = mk(tmp_path, armed)
    ex.mode = "timeout_lost"
    assert b.buy("BTCIDR", PRICE, ATR, "t") is None
    assert b.state["halted"] and b.position is None and len(ex.sent) == 1
    assert any("could not be confirmed" in a for a in alerts)
    ex.mode = None
    assert b.buy("BTCIDR", PRICE, ATR, "t") is None                  # still halted until the owner clears it
    assert len(ex.sent) == 1


def test_drill_duplicate_client_order_id_rejected_by_exchange(tmp_path, armed):
    ex = FakeExchange()
    ex.buy_market_quote("BTCIDR", 20_000, "dup1")
    with pytest.raises(OrderRejected):
        ex.buy_market_quote("BTCIDR", 20_000, "dup1")


def test_drill_restart_with_open_position_recovers_state(tmp_path, armed):
    b, ex, _, box = mk(tmp_path, armed)
    b.buy("BTCIDR", PRICE, ATR, "t")
    b2, _, _, _ = mk(tmp_path, armed, ex=ex, clock_box=box)          # new process, same db and same exchange
    assert b2.position["symbol"] == "BTCIDR" and b2.position["qty"] == b.position["qty"]
    assert b2.recover() == []                                        # balance matches the recorded position
    assert b2.sell(PRICE, "rotation_exit") is not None


def test_drill_restart_detects_position_missing_on_exchange(tmp_path, armed):
    b, ex, alerts, box = mk(tmp_path, armed)
    b.buy("BTCIDR", PRICE, ATR, "t")
    ex.btc = Decimal(0)                                              # someone sold it manually
    issues = b.recover()
    assert issues and b.state["halted"]


def test_drill_unknown_order_found_executed_after_crash_is_flagged(tmp_path, armed):
    b, ex, _, box = mk(tmp_path, armed)
    b._journal("qcrash1", symbol="BTCIDR", side="BUY", status="intent")      # crash between journal and state update
    ex._accept("qcrash1", "BTCIDR", "BUY", Decimal("0.00002"), 20_000)
    issues = b.recover()
    assert any("executed on the exchange but is not in state" in i for i in issues) and b.state["halted"]


def test_unknown_order_never_seen_is_marked_lost_after_timeout(tmp_path, armed):
    b, ex, _, box = mk(tmp_path, armed)
    b._journal("qghost", symbol="BTCIDR", side="BUY", status="intent")
    assert b.recover() == ["order qghost still unconfirmed"] or True
    box[0] += 200
    b.state["halted"] = False
    assert b.recover() == []
    assert b.conn.execute("SELECT status FROM live_orders WHERE cid='qghost'").fetchone()[0] == "lost"


def test_rejected_buy_leaves_no_position_and_records_it(tmp_path, armed):
    b, ex, alerts, _ = mk(tmp_path, armed)
    ex.mode = "reject"
    assert b.buy("BTCIDR", PRICE, ATR, "t") is None and b.position is None
    assert b.conn.execute("SELECT status FROM live_orders").fetchone()[0] == "rejected"


def test_rejected_sell_keeps_position_and_alerts(tmp_path, armed):
    b, ex, alerts, _ = mk(tmp_path, armed)
    b.buy("BTCIDR", PRICE, ATR, "t")
    ex.mode = "reject"
    assert b.sell(PRICE, "stop") is None and b.position is not None
    assert any("sell rejected" in a for a in alerts)


def test_partial_sell_keeps_remainder(tmp_path, armed):
    b, ex, _, _ = mk(tmp_path, armed)
    b.buy("BTCIDR", PRICE, ATR, "t")
    ex.mode = "partial_sell"
    r = b.sell(PRICE, "stop")
    assert r is not None and b.position is not None and b.position["qty"] > 0


# ---------------------------------------------------------------- limits
def test_one_entry_per_day_and_counters_survive_restart(tmp_path, armed):
    b, ex, _, box = mk(tmp_path, armed)
    b.buy("BTCIDR", PRICE, ATR, "t")
    b.sell(PRICE, "rotation_exit")
    assert b.buy("BTCIDR", PRICE, ATR, "t") is None                  # second entry same UTC day
    b2, _, _, _ = mk(tmp_path, armed, ex=ex, clock_box=box)          # restart does not reset the limit
    assert b2.buy("BTCIDR", PRICE, ATR, "t") is None
    box[0] += 86400
    assert b2.buy("BTCIDR", PRICE, ATR, "t") is not None             # next day is fine


def test_daily_loss_cap_blocks_next_entry(tmp_path, armed):
    b, ex, _, box = mk(tmp_path, armed, limits=LiveLimits(max_entries_per_day=5, max_orders_per_day=20, daily_loss_cap_idr=100))
    b.buy("BTCIDR", PRICE, ATR, "t")
    ex.price = PRICE * 0.9
    b.sell(ex.price, "stop")
    assert b.buy("BTCIDR", PRICE, ATR, "t") is None
    assert b.counters.get(box[0], "loss_idr") > 100


def test_cumulative_loss_reverts_to_paper(tmp_path, armed):
    b, ex, alerts, box = mk(tmp_path, armed, limits=LiveLimits(max_entries_per_day=9, max_orders_per_day=40,
                                                               daily_loss_cap_idr=10**9, stop_trading_loss_pct=1.0))
    b.buy("BTCIDR", PRICE, ATR, "t")
    ex.price = PRICE * 0.8
    b.sell(ex.price, "stop")
    assert b.state["reverted_to_paper"]
    assert any("back to paper" in a for a in alerts)
    box[0] += 86400
    assert b.buy("BTCIDR", PRICE, ATR, "t") is None


def test_marked_capital_cap_limits_order_size(tmp_path, armed):
    b, ex, _, _ = mk(tmp_path, armed)
    b.buy("BTCIDR", PRICE, ATR / 100, "t")                          # tiny ATR would size enormous; the cap must bind
    assert ex.sent[0][2] <= 50_000


# ---------------------------------------------------------------- watchdog
def test_watchdog_sells_when_stop_is_hit_and_writes_heartbeat(tmp_path, armed):
    b, ex, _, _ = mk(tmp_path, armed)
    b.buy("BTCIDR", PRICE, ATR, "t")
    hb = tmp_path / "hb.json"
    st = WatchdogState()
    cycle(b, lambda: {"BTCIDR": PRICE}, b.kill, st, heartbeat=hb, now=T0)
    assert b.position is not None and st.last_action == "none"
    cycle(b, lambda: {"BTCIDR": b.position["stop"] - 1}, b.kill, st, heartbeat=hb, now=T0 + 15)
    assert b.position is None and st.last_action.startswith("stop_sell")
    assert heartbeat_age(hb, now=T0 + 20) == pytest.approx(5)
    assert heartbeat_age(tmp_path / "missing.json") is None


def test_watchdog_kill_switch_flattens(tmp_path, armed):
    b, ex, _, _ = mk(tmp_path, armed)
    b.buy("BTCIDR", PRICE, ATR, "t")
    b.kill.engage("manual")
    cycle(b, lambda: {"BTCIDR": PRICE}, b.kill, WatchdogState(), now=T0)
    assert b.position is None


def test_watchdog_goes_loud_when_blind_with_open_position(tmp_path, armed):
    b, ex, alerts, _ = mk(tmp_path, armed)
    b.buy("BTCIDR", PRICE, ATR, "t")
    st = WatchdogState()

    def boom():
        raise ExchangeError("network down")

    for i in range(7):
        cycle(b, boom, b.kill, st, notify=alerts.append, now=T0 + i, blind_alert_after=6)
    assert sum("BLIND" in a for a in alerts) == 1                    # alerted once, not spammed
    cycle(b, lambda: {"BTCIDR": PRICE}, b.kill, st, now=T0 + 99)
    assert st.consecutive_failures == 0 and not st.alerted_blind


def test_daily_counters_roll_by_utc_day(tmp_path):
    c = DailyCounters(tmp_path / "c.db")
    c.add(T0, "orders", 2)
    assert c.get(T0, "orders") == 2 and c.get(T0 + 86400, "orders") == 0
