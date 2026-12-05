"""Backtest <-> runner parity: the engine and `decide` must trade the same way on the same bars."""
import numpy as np
import pandas as pd

from quant.backtest.engine import BTConfig, run
from quant.signals import daily_models
from quant.signals.decision import DAY, decide, expected_last_day, is_fresh, replay
from quant.signals.trend_breakout import Costs

ZERO = Costs(0, 0, 0, 0)
START = 1_704_067_200  # 2024-01-01 00:00 UTC (a Monday)


def synthetic_h4(seed: int, days: int = 700, drift_cycle: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 6
    # alternating up/down regimes so the weekly rotation actually rotates and goes to cash
    drift = np.where((np.arange(n) // (drift_cycle * 6)) % 2 == 0, 0.0009, -0.0007)
    rets = drift + rng.normal(0, 0.012, n)
    close = 1_000_000 * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]]
    hi = np.maximum(open_, close) * (1 + rng.uniform(0, 0.004, n))
    lo = np.minimum(open_, close) * (1 - rng.uniform(0, 0.004, n))
    return pd.DataFrame({"open_time": START + np.arange(n) * 14_400, "open": open_, "high": hi, "low": lo,
                         "close": close, "volume": np.ones(n)})


def parity_cfg(**kw) -> BTConfig:
    base = dict(costs=ZERO, maker_fee_pct=0.0, entry="taker", exit_mode="none", stop_atr_mult=20.0,
                max_hold_bars=10**9, regime_exit=False, daily_loss_pct=100, weekly_loss_pct=100,
                max_dd_pct_initial=10_000, max_allocation=10**12, risk_pct=1.0)
    base.update(kw)
    return BTConfig(**base)


def frames():
    return daily_models.weekly_rotation({"BTCIDR": synthetic_h4(1), "ETHIDR": synthetic_h4(2)})


def _engine_trades(fr, **kw):
    t = run(fr, parity_cfg(**kw)).trades
    assert "stop" not in set(t.reason), "parity setup must not stop out"
    return t


def test_runner_and_engine_make_identical_trades_with_same_bar_rotation():
    fr = frames()
    events = replay(fr)
    entries = [e for e in events if e["action"] == "enter"]
    assert len(entries) >= 3, "synthetic data must produce several trades or the test is vacuous"
    trades = _engine_trades(fr, same_bar_rotation=True)
    assert len(trades) == len(entries)
    for (_, tr), ev in zip(trades.iterrows(), entries, strict=True):
        assert tr.symbol == ev["symbol"]
        assert tr.entry_time == ev["day"] + DAY          # decided on day D close, filled at D+1 open
    exits = [e for e in events if e["action"] == "exit"]
    closed = trades[trades.reason != "end_of_data"]
    for (_, tr), ev in zip(closed.iterrows(), exits, strict=True):
        assert tr.symbol == ev["symbol"] and tr.exit_time == ev["day"] + DAY


def test_legacy_engine_rotates_one_bar_later_than_the_runner():
    """Documents the divergence the draft had: exit and re-entry were separated by one extra bar."""
    fr = frames()
    legacy = _engine_trades(fr, same_bar_rotation=False)
    same = _engine_trades(fr, same_bar_rotation=True)
    back_to_back = [(a, b) for a, b in zip(same.exit_time.iloc[:-1], same.entry_time.iloc[1:], strict=True) if a == b]
    assert back_to_back, "need at least one same-day rotation in the fixture"
    legacy_gaps = (legacy.entry_time.iloc[1:].to_numpy() - legacy.exit_time.iloc[:-1].to_numpy())
    assert (legacy_gaps >= DAY).all() and (legacy_gaps > 0).any()
    assert len(legacy) <= len(same)


def test_expected_last_day_and_freshness():
    now = START + 5 * DAY + 3600           # 01:00 UTC on day 5
    assert expected_last_day(now) == START + 4 * DAY
    assert is_fresh(START + 4 * DAY, now)
    assert not is_fresh(START + 3 * DAY, now)   # a missing day must NOT be treated as fresh


def test_decide_is_deterministic_on_truncated_history():
    fr = frames()
    cut = {s: f.iloc[:300] for s, f in fr.items()}
    assert decide(cut, None)[:2] == decide(cut, None)[:2]
