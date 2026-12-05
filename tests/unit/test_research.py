import numpy as np
import pandas as pd
import pytest

from quant.research import d2
from quant.research.benchmarks import buy_and_hold_equity, equity_stats, sma_filter_equity
from quant.research.ledger import LEGACY_VARIANTS, Ledger
from quant.research.stats import autocorr1, p_mean_le_zero, robustness, sidak_adjust, stationary_bootstrap_means
from quant.signals import daily_models
from tests.unit.test_parity import synthetic_h4


# ---------------- ledger ----------------
def test_ledger_counts_distinct_variants_and_is_idempotent(tmp_path):
    lg = Ledger(tmp_path / "l.db")
    assert lg.n_trials() == LEGACY_VARIANTS
    a = lg.declare("x", {"k": 1})
    assert lg.declare("x", {"k": 1}) == a and lg.n_trials() == LEGACY_VARIANTS + 1   # re-run is not a new trial
    lg.declare("x", {"k": 2})                                                         # changed param IS a new trial
    lg.declare("y", {"k": 1})
    assert lg.n_trials() == LEGACY_VARIANTS + 3


def test_ledger_declared_but_never_recorded_still_counts_and_persists(tmp_path):
    lg = Ledger(tmp_path / "l.db")
    lg.declare("never-finished", {"a": 1})
    lg.close()
    lg2 = Ledger(tmp_path / "l.db")
    assert lg2.n_trials() == LEGACY_VARIANTS + 1
    row = lg2.rows()[0]
    assert row["recorded_at"] is None and row["declared_at"]


def test_ledger_record_and_unknown_id(tmp_path):
    lg = Ledger(tmp_path / "l.db")
    i = lg.declare("x", {"k": 1})
    lg.record(i, {"expR": 0.5}, "PROMISING")
    assert lg.rows()[0]["verdict"] == "PROMISING"
    with pytest.raises(KeyError):
        lg.record(999, {}, "x")


# ---------------- stats ----------------
def test_sidak_adjustment():
    assert sidak_adjust(0.01, 1) == pytest.approx(0.01)
    assert sidak_adjust(0.01, 17) == pytest.approx(1 - 0.99**17)
    with pytest.raises(ValueError):
        sidak_adjust(0.01, 0)


def test_bootstrap_b1_detects_a_real_mean_and_not_noise():
    rng = np.random.default_rng(0)
    assert p_mean_le_zero(rng.normal(0.5, 1, 200), 1) < 0.01
    noise = rng.normal(0.0, 1, 200)
    noise -= noise.mean()                            # sample mean exactly 0 => resampled means straddle 0
    assert 0.35 < p_mean_le_zero(noise, 1) < 0.65


def test_block_bootstrap_is_less_confident_on_autocorrelated_data():
    rng = np.random.default_rng(3)
    x = np.zeros(150)
    e = rng.normal(0, 1, 150)
    for i in range(1, 150):                     # AR(1), phi=0.8: runs of good and bad trades
        x[i] = 0.8 * x[i - 1] + e[i]
    x = x + 0.25
    assert autocorr1(x) > 0.5
    p_iid, p_block = p_mean_le_zero(x, 1, seed=1), p_mean_le_zero(x, 8, seed=1)
    assert p_block > p_iid                       # i.i.d. bootstrap overstated significance


def test_bootstrap_validates_inputs_and_mean_block_one_is_iid_sized():
    with pytest.raises(ValueError):
        stationary_bootstrap_means(np.array([]))
    with pytest.raises(ValueError):
        stationary_bootstrap_means(np.array([1.0, 2.0]), mean_block=0.5)
    m = stationary_bootstrap_means(np.array([1.0, 2.0, 3.0]), 2000, 1.0)
    assert 1.8 < m.mean() < 2.2


def test_robustness_summary_shape():
    r = np.array([2.0, -1.0, 1.5, -1.0, 0.8, 1.2, -1.0, 2.5])
    years = np.array([2020, 2020, 2021, 2021, 2022, 2022, 2023, 2023])
    rb = robustness(r, years, n_trials=27, n_boot=2000)
    assert rb["n"] == 8 and rb["n_trials"] == 27 and rb["years_positive"] == "4/4"
    assert rb["p_adj_sidak"] >= rb["p_worst_block"]          # adjusting for trials can only raise p
    assert set(rb["p_mean_le0_by_block"]) == {"b1", "b4", "b8"}
    assert robustness(np.array([]), np.array([]), 1) == {"n": 0}


# ---------------- benchmarks ----------------
def _daily(seed, days=500):
    return daily_models._daily({"X": synthetic_h4(seed, days=days)})["X"]


def test_equity_stats_known_values():
    idx = pd.date_range("2024-01-01", periods=366, freq="D")
    eq = pd.Series(np.linspace(100, 200, 366), index=idx)
    s = equity_stats(eq)
    assert s["total_return_pct"] == 100.0 and 99 < s["cagr_pct"] < 101 and s["max_dd_pct"] == 0.0
    dd = equity_stats(pd.Series([100, 120, 60, 90], index=pd.date_range("2024-01-01", periods=4)))
    assert dd["max_dd_pct"] == -50.0


def test_sma_filter_has_no_lookahead():
    a = {"A": _daily(1), "B": _daily(2)}
    base = sma_filter_equity(a)
    b = {s: d.copy() for s, d in a.items()}
    for d in b.values():                          # rewrite the last 60 days of history
        d.loc[d.index[-60:], "close"] = d["close"].iloc[-60:] * 5.0
    mutated = sma_filter_equity(b)
    pd.testing.assert_series_equal(base.iloc[:-61], mutated.iloc[:-61])


def test_buy_and_hold_pays_entry_cost():
    daily = {"A": _daily(1)}
    free = buy_and_hold_equity(daily, cost_pct=0.0)
    paid = buy_and_hold_equity(daily, cost_pct=1.0)
    assert free.iloc[0] == pytest.approx(1.0) and paid.iloc[0] == pytest.approx(0.99)


# ---------------- D2 harness ----------------
@pytest.fixture(scope="module")
def h4():
    return {"BTCIDR": synthetic_h4(1), "ETHIDR": synthetic_h4(2)}


def test_variant_is_declared_before_it_is_recorded(tmp_path, h4):
    lg = Ledger(tmp_path / "l.db")
    out = d2.evaluate(h4, d2.Variant("parity_baseline"), lg)
    row = lg.rows()[0]
    assert row["declared_at"] <= row["recorded_at"] and row["verdict"] == out["verdict"]
    assert out["metrics"]["trades"] >= 3 and "p_adj_sidak" in out["robustness"]


def test_full_report_counts_every_variant_and_stress_is_monotone(tmp_path, h4):
    lg = Ledger(tmp_path / "l.db")
    rep = d2.full_report(h4, lg)
    assert rep["n_trials_total"] == LEGACY_VARIANTS + len(d2.standard_variants())
    s = rep["stress"]
    assert s["base"]["net_pnl"] >= s["fees_x2"]["net_pnl"] >= s["both_x2"]["net_pnl"]
    assert s["base"]["net_pnl"] >= s["slippage_x2"]["net_pnl"] >= s["both_x2"]["net_pnl"]
    assert set(rep["benchmarks"]) == {"buy_and_hold_equal_weight", "sma100_filter_equal_weight"}
    md = d2.to_markdown(rep)
    assert "parity_baseline" in md and "Cost stress" in md
    again = d2.full_report(h4, lg)                    # re-running identical variants is not a new trial
    assert again["n_trials_total"] == rep["n_trials_total"]


def test_legacy_and_parity_execution_differ_on_trades(h4):
    leg, _, _ = d2.run_variant(h4, d2.Variant("a", same_bar_rotation=False))
    par, _, _ = d2.run_variant(h4, d2.Variant("b", same_bar_rotation=True))
    assert list(leg.trades.entry_time) != list(par.trades.entry_time)


def test_bigger_risk_means_bigger_positions_but_vol_target_is_also_reachable(h4):
    small, _, _ = d2.run_variant(h4, d2.Variant("s", risk_pct=0.25))
    big, _, _ = d2.run_variant(h4, d2.Variant("b", risk_pct=2.0))
    assert big.trades.notional.iloc[0] > small.trades.notional.iloc[0]
    vt, _, _ = d2.run_variant(h4, d2.Variant("v", sizing="vol_target", target_vol_pct=15))
    assert vt.trades.notional.iloc[0] > small.trades.notional.iloc[0]


def test_verdict_requires_trial_adjusted_significance():
    m = {"profit_factor": 2.0}
    halves = {"H1": {"expR": 0.4}, "H2": {"expR": 0.3}}
    good = {"n": 75, "years_positive": "6/8", "p_adj_sidak": 0.01, "expR_wo_top3": 0.2}
    assert d2.verdict(m, good, halves) == "PROMISING"
    assert d2.verdict(m, {**good, "p_adj_sidak": 0.2}, halves) == "REJECT"
    assert d2.verdict(m, {**good, "n": 250}, halves) == "CANDIDATE"
    assert d2.verdict(m, {**good, "years_positive": "3/8"}, halves) == "REJECT"
    assert d2.verdict(m, {"n": 0}, {}) == "REJECT"
