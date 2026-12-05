import math

import pytest

from quant.portfolio.sizing import SizingConfig, order_notional


def kw(**o):
    base = dict(equity=1_000_000, cash=1_000_000, fill=100.0, stop=90.0, atr=3.0, est_round_trip=0.0, fee_in=0.0)
    base.update(o)
    return base


def test_fixed_fractional_loses_risk_pct_on_stop():
    cfg = SizingConfig(risk_pct=0.25, max_allocation=10**9)
    n = order_notional(cfg, **kw())
    # stop is 10% below fill -> notional * 10% == 0.25% of equity
    assert n * 0.10 == pytest.approx(2500)


def test_fixed_fractional_includes_round_trip_cost():
    cfg = SizingConfig(risk_pct=0.25, max_allocation=10**9)
    free = order_notional(cfg, **kw())
    paid = order_notional(cfg, **kw(est_round_trip=0.01))
    assert paid < free


def test_caps_allocation_and_cash_after_fee():
    cfg = SizingConfig(risk_pct=100, max_allocation=50_000)
    assert order_notional(cfg, **kw()) == 50_000
    cfg2 = SizingConfig(risk_pct=100, max_allocation=10**9)
    assert order_notional(cfg2, **kw(cash=10_000, fee_in=0.01)) == pytest.approx(10_000 / 1.01)


def test_vol_target_scales_inverse_to_volatility():
    cfg = SizingConfig(mode="vol_target", target_vol_pct=15, max_allocation=10**9)
    calm = order_notional(cfg, **kw(atr=1.0))
    wild = order_notional(cfg, **kw(atr=4.0))
    assert calm == pytest.approx(wild * 4)
    daily_target = 0.15 / math.sqrt(365)
    assert calm == pytest.approx(1_000_000 * daily_target / (1.25 * 1.0 / 100))


def test_vol_target_ignores_stop_distance():
    cfg = SizingConfig(mode="vol_target", max_allocation=10**9)
    assert order_notional(cfg, **kw(stop=50.0)) == order_notional(cfg, **kw(stop=99.0))


@pytest.mark.parametrize("bad", [dict(stop=100.0), dict(stop=150.0), dict(fill=0.0), dict(fill=float("nan"))])
def test_fixed_fractional_refuses_impossible_inputs(bad):
    assert order_notional(SizingConfig(max_allocation=10**9), **kw(**bad)) == 0.0


def test_vol_target_refuses_bad_atr():
    cfg = SizingConfig(mode="vol_target")
    assert order_notional(cfg, **kw(atr=0.0)) == 0.0
    assert order_notional(cfg, **kw(atr=float("nan"))) == 0.0


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        SizingConfig(mode="martingale")
