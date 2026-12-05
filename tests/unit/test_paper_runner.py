"""End-to-end runner tests with a fake exchange client and synthetic candles (no network)."""
import pytest

from quant.data.collectors.indodax_public import ExchangeError
from quant.data.frames import load_frame
from quant.database.candle_store import CandleStore
from quant.execution.paper_broker import PaperBroker, PaperConfig
from quant.runners import paper
from quant.signals import daily_models
from quant.signals.decision import DAY, expected_last_day, replay
from tests.unit.test_parity import START, synthetic_h4

EXCH = {"data_quality": {"max_spread_pct": 0.5}}


def _entry_day() -> int:
    """A day on which the strategy really enters, so the tests exercise buying rather than 'stay in IDR'."""
    fr = daily_models.weekly_rotation({"BTCIDR": synthetic_h4(1), "ETHIDR": synthetic_h4(2)})
    days = [e["day"] for e in replay(fr) if e["action"] == "enter" and e["day"] >= START + 400 * DAY]
    assert days, "fixture must contain a late entry"
    return days[0]


ENTRY_DAY = _entry_day()
DAYS = (ENTRY_DAY - START) // DAY + 1       # synthetic history ends with the entry day's last 4H bar
NOW = START + DAYS * DAY + 300               # 00:05 UTC, just after that day completed


class FakeClient:
    def __init__(self, bid=1_000_000.0, spread=0.001):
        self.bid = {s: bid for s in paper.SYMBOLS}
        self.spread = spread

    def _ask(self, s):
        return self.bid[s] * (1 + self.spread)

    def book_ticker(self, s):
        return {"bidPrice": str(self.bid[s]), "askPrice": str(self._ask(s))}

    def depth(self, s, limit=20):
        return {"bids": [[str(self.bid[s] - i), "1"] for i in range(20)],
                "asks": [[str(self._ask(s) + i), "1"] for i in range(20)]}

    def ohlc(self, *a, **k):
        return []

    def pairs(self):
        return [{"id": "btcidr", "trade_fee_percent_taker": 0.2, "trade_fee_percent_maker": 0.1}]


def seed_store(path, days=DAYS, drop=()):
    store = CandleStore(path)
    for seed, sym in ((1, "BTCIDR"), (2, "ETHIDR")):
        df = synthetic_h4(seed, days=days)
        rows = [{"Time": int(r.open_time), "Open": r.open, "High": r.high, "Low": r.low, "Close": r.close,
                 "Volume": r.volume} for r in df.itertuples() if int(r.open_time) not in drop]
        store.upsert(sym, "240", rows)
    return store


@pytest.fixture
def env(tmp_path):
    store = seed_store(tmp_path / "c.db")
    broker = PaperBroker(tmp_path / "p.db", PaperConfig())
    yield store, broker, FakeClient()
    store.close()


def n_trades(broker):
    return broker.conn.execute("SELECT COUNT(*) FROM paper_trades").fetchone()[0]


def test_run_decides_once_per_day_and_is_idempotent(env):
    store, broker, client = env
    r1 = paper.run_once(client=client, store=store, broker=broker, exch_cfg=EXCH, now=NOW)
    assert r1.rc == 0 and broker.state["last_decision_day"] == ENTRY_DAY == expected_last_day(NOW)
    assert broker.position is not None and n_trades(broker) == 1          # it really bought
    held = broker.position["symbol"]
    r2 = paper.run_once(client=client, store=store, broker=broker, exch_cfg=EXCH, now=NOW + 3600)   # hourly cron
    assert r2.rc == 0 and n_trades(broker) == 1 and r2.action == "none"
    assert broker.position["symbol"] == held                              # no double buy, no churn


def test_stop_fires_even_when_candle_data_is_unusable(tmp_path):
    gap = START + (DAYS - 1) * DAY + 8 * 3600              # one 4H bar missing from yesterday => recent gap => invalid
    store = seed_store(tmp_path / "c.db", drop={gap})
    broker = PaperBroker(tmp_path / "p.db", PaperConfig())
    broker.buy("BTCIDR", 1_000_000.0, 30_000.0, "t", now_ts=NOW)
    assert broker.position is not None
    client = FakeClient(bid=broker.position["stop"] - 1)                  # crash through the stop
    rep = paper.run_once(client=client, store=store, broker=broker, exch_cfg=EXCH, now=NOW)
    assert broker.position is None
    sells = broker.conn.execute("SELECT reason FROM paper_trades WHERE side='SELL'").fetchall()
    assert sells == [("stop",)]
    assert rep.rc == 2 and "NO DECISION" in rep.action                 # data problem is still reported
    assert broker.state["last_decision_day"] is None                    # and no daily decision was taken


def test_recent_gap_blocks_decision_but_old_gap_does_not(tmp_path):
    old_gap = START + (DAYS - 100) * DAY + 8 * 3600           # old gap, but inside the 260-day warmup window
    store = seed_store(tmp_path / "c.db", drop={old_gap})
    broker = PaperBroker(tmp_path / "p.db", PaperConfig())
    rep = paper.run_once(client=FakeClient(), store=store, broker=broker, exch_cfg=EXCH, now=NOW)
    assert rep.rc == 0 and broker.state["last_decision_day"] == expected_last_day(NOW)
    assert broker.position is not None            # the old gap did not stop a real entry


def test_stale_decision_day_fails_closed(env):
    store, broker, client = env
    h4 = {s: load_frame(store, s, "240") for s in paper.SYMBOLS}
    frames = daily_models.weekly_rotation(h4)
    bid = {s: 1_000_000.0 for s in paper.SYMBOLS}
    # pretend a full extra day has passed without new candles: decision day is no longer 'yesterday'
    target, action = paper.daily_decision(broker, frames, bid, dict(bid), NOW + DAY)
    assert "stale-data" in action and broker.state["last_decision_day"] is None
    ev = broker.conn.execute("SELECT level, msg FROM paper_events").fetchall()
    assert any(level == "WARN" and "stale decision day" in msg for level, msg in ev)


def test_invalid_books_stop_everything(env):
    store, broker, _ = env
    bad = FakeClient(spread=0.05)                     # 5% spread > 0.5% limit
    rep = paper.run_once(client=bad, store=store, broker=broker, exch_cfg=EXCH, now=NOW)
    assert rep.rc == 2 and broker.state["last_decision_day"] is None and n_trades(broker) == 0


def test_halt_flattens_position_via_runner(env):
    store, broker, client = env
    broker.buy("BTCIDR", 1_000_000.0, 30_000.0, "t", now_ts=NOW)
    broker.state["halted"] = True
    paper.run_once(client=client, store=store, broker=broker, exch_cfg=EXCH, now=NOW)
    assert broker.position is None
    assert ("halt_flatten",) in broker.conn.execute("SELECT reason FROM paper_trades WHERE side='SELL'").fetchall()


def test_paper_config_takes_fee_from_exchange_and_never_below_measured():
    risk = {"initial_capital_idr": 1_000_000, "max_active_allocation_idr": 500_000, "risk_per_trade_pct": 0.25,
            "max_drawdown_pct_of_initial": 5.0}
    pairs = [{"id": "btcidr", "trade_fee_percent_taker": 0.21, "trade_fee_percent_maker": 0.1}]
    assert paper.build_paper_config(risk, {}, pairs).taker_fee_pct == 0.21
    assert paper.build_paper_config(risk, {"fees": {"measured_taker_effective_pct": 0.31}}, pairs).taker_fee_pct == 0.31
    with pytest.raises(ExchangeError):
        paper.build_paper_config(risk, {}, [])        # fee unknown => refuse, do not guess
