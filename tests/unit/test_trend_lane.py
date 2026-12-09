import numpy as np
import pandas as pd

from quant.research import trend_lane as tl
from quant.research.ledger import LEGACY_VARIANTS, Ledger
from tests.unit.test_parity import synthetic_h4


def px(seed_a=1, seed_b=2, days=700):
    h4 = {"BTCIDR": synthetic_h4(seed_a, days), "ETHIDR": synthetic_h4(seed_b, days)}
    from quant.signals.daily_models import _daily
    return h4, _daily(h4)


def test_variants_declared_before_results_and_counted(tmp_path):
    h4, _ = px()
    lg = Ledger(tmp_path / "l.db")
    rep = tl.run_lane(h4, lg)
    rows = lg.rows()
    assert len(rows) == 2 and lg.n_trials() == LEGACY_VARIANTS + 2
    assert all(r["declared_at"] <= r["recorded_at"] for r in rows) and rep["results"]
    tl.run_lane(h4, lg)
    assert lg.n_trials() == LEGACY_VARIANTS + 2          # re-run is free


def test_weights_use_yesterdays_signal_no_lookahead():
    _, daily = px()
    from quant.research.benchmarks import _close_matrix
    p = _close_matrix(daily)
    v = tl.TrendVariant("t", "equal_weight")
    full = tl.weights(p, v)
    cut = tl.weights(p.iloc[:500], v)
    assert (full.iloc[:500].to_numpy() == cut.to_numpy()).all()
    assert (full.iloc[0] == 0).all()


def test_single_coin_never_holds_more_than_one_coin():
    _, daily = px()
    from quant.research.benchmarks import _close_matrix
    w = tl.weights(_close_matrix(daily), tl.TrendVariant("t", "single_coin"))
    assert (w.sum(axis=1) <= 1.0 + 1e-9).all() and ((w > 0).sum(axis=1) <= 1).all()


def test_higher_fees_lower_returns():
    _, daily = px()
    from quant.research.benchmarks import _close_matrix
    p = _close_matrix(daily)
    a = tl.daily_returns(p, tl.TrendVariant("t")).sum()
    b = tl.daily_returns(p, tl.TrendVariant("t", fee_mult=2.0)).sum()
    assert b < a and tl.one_way_cost_pct(2.0) > tl.one_way_cost_pct(1.0)


def test_random_walk_is_rejected(tmp_path):
    def walk(seed):
        d = synthetic_h4(seed, days=700)
        r = np.random.default_rng(seed).normal(0, 0.012, len(d))
        c = 1e6 * np.exp(np.cumsum(r))
        d["close"] = c; d["open"] = np.r_[c[0], c[:-1]]
        d["high"] = np.maximum(d["open"], c) * 1.002; d["low"] = np.minimum(d["open"], c) * 0.998
        return d
    rep = tl.run_lane({"BTCIDR": walk(7), "ETHIDR": walk(8)}, Ledger(tmp_path / "l.db"))
    assert rep["eligible_for_paper"] == [] and pd is not None


def test_unknown_mode_raises():
    import pytest
    _, daily = px()
    from quant.research.benchmarks import _close_matrix
    with pytest.raises(ValueError):
        tl.weights(_close_matrix(daily), tl.TrendVariant("t", "moon"))
