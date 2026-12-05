import pandas as pd
import pytest

from quant.execution.paper_broker import PaperBroker, PaperConfig
from quant.signals.decision import decide


def test_buy_sizes_by_risk_and_persists(tmp_path):
    b = PaperBroker(tmp_path / "p.db")
    p = b.buy("BTCIDR", ask=1_000_000_000, atr=30_000_000, reason="t")
    assert p is not None
    loss_at_stop = p["qty"] * (p["entry"] - p["stop"])
    assert loss_at_stop < 2_500 + 1e-6 and p["risk_idr"] == pytest.approx(2_500, rel=1e-6)
    b2 = PaperBroker(tmp_path / "p.db")                     # restart
    assert b2.position["symbol"] == "BTCIDR" and b2.state["cash"] == pytest.approx(b.state["cash"])


def test_no_second_position_and_sell_pnl(tmp_path):
    b = PaperBroker(tmp_path / "p.db")
    b.buy("BTCIDR", 100.0, 1.0, "t")
    assert b.buy("ETHIDR", 100.0, 1.0, "t") is None
    r = b.sell(110.0, "x")
    assert r["pnl"] > 0 and b.position is None
    assert b.sell(110.0, "x") is None


def test_min_order_skip(tmp_path):
    b = PaperBroker(tmp_path / "p.db", PaperConfig(min_order_idr=10_000_000))
    assert b.buy("BTCIDR", 100.0, 1.0, "t") is None and b.position is None


def test_drawdown_halts_new_entries(tmp_path):
    b = PaperBroker(tmp_path / "p.db", PaperConfig(risk_pct=50, max_allocation=1_000_000, stop_atr_mult=0.5))
    b.buy("BTCIDR", 100.0, 10.0, "t")
    b.mark({"BTCIDR": 10.0})
    assert b.state["halted"]
    b.sell(10.0, "x")
    assert b.buy("BTCIDR", 100.0, 10.0, "t") is None


def _frames(sig_a, exit_a, sig_b=False):
    def f(sig, ex):
        return pd.DataFrame({"open_time": [0, 86400], "signal": [False, sig], "exit_signal": [False, ex],
                             "atr": [1.0, 2.0]})
    return {"BTCIDR": f(sig_a, exit_a), "ETHIDR": f(sig_b, not sig_b)}


def test_decide_rules():
    t, day, atr = decide(_frames(True, False), None)
    assert t == "BTCIDR" and day == 86400 and atr["BTCIDR"] == 2.0
    t, _, _ = decide(_frames(False, True, sig_b=True), "BTCIDR")   # held BTC exits, rotate to ETH
    assert t == "ETHIDR"
    t, _, _ = decide(_frames(False, False), "BTCIDR")               # hold
    assert t == "BTCIDR"
    t, _, _ = decide(_frames(False, True), "BTCIDR")                # exit to cash
    assert t is None


def test_halt_flattens_open_position(tmp_path):
    b = PaperBroker(tmp_path / "p.db", PaperConfig(risk_pct=50, max_allocation=1_000_000, stop_atr_mult=0.5))
    b.buy("BTCIDR", 100.0, 10.0, "t")
    b.mark({"BTCIDR": 10.0})
    assert b.state["halted"] and b.position is not None
    res = b.enforce_halt({"BTCIDR": 10.0})
    assert res["reason"] == "halt_flatten" and b.position is None


def test_halt_flatten_can_be_disabled_and_is_noop_when_not_halted(tmp_path):
    b = PaperBroker(tmp_path / "p.db", PaperConfig(flatten_on_halt=False))
    b.buy("BTCIDR", 1_000_000_000, 30_000_000, "t")
    assert b.enforce_halt({"BTCIDR": 1.0}) is None and b.position is not None   # not halted
    b.state["halted"] = True
    assert b.enforce_halt({"BTCIDR": 1.0}) is None and b.position is not None   # flatten disabled


def test_cooldown_after_stop_blocks_reentry_then_expires(tmp_path):
    b = PaperBroker(tmp_path / "p.db", PaperConfig(cooldown_days_after_stop=2))
    b.buy("BTCIDR", 1_000_000_000, 30_000_000, "t", now_ts=1_000)
    b.sell(900_000_000, "stop", now_ts=1_000)
    assert b.buy("BTCIDR", 1_000_000_000, 30_000_000, "t", now_ts=1_000 + 86400) is None       # inside cooldown
    assert b.buy("BTCIDR", 1_000_000_000, 30_000_000, "t", now_ts=1_000 + 2 * 86400 + 1) is not None


def test_cooldown_not_triggered_by_non_stop_exit_and_survives_restart(tmp_path):
    cfg = PaperConfig(cooldown_days_after_stop=2)
    b = PaperBroker(tmp_path / "p.db", cfg)
    b.buy("BTCIDR", 1_000_000_000, 30_000_000, "t", now_ts=1_000)
    b.sell(1_100_000_000, "rotation_exit", now_ts=1_000)
    assert b.buy("BTCIDR", 1_000_000_000, 30_000_000, "t", now_ts=1_001) is not None
    b.sell(900_000_000, "stop", now_ts=2_000)
    b2 = PaperBroker(tmp_path / "p.db", cfg)                                                    # restart
    assert b2.buy("BTCIDR", 1_000_000_000, 30_000_000, "t", now_ts=2_100) is None


def test_vol_target_sizing_in_broker(tmp_path):
    b = PaperBroker(tmp_path / "p.db", PaperConfig(sizing="vol_target", target_vol_pct=15, max_allocation=10**9,
                                                   initial_equity=1_000_000, taker_fee_pct=0.0, slippage_pct=0.0))
    p = b.buy("BTCIDR", 1_000_000_000, 30_000_000, "t")       # ATR 3% of price
    notional = p["qty"] * p["entry"]
    assert 200_000 < notional < 300_000                          # ~26% of equity, not the ~2.6% fixed-risk size
