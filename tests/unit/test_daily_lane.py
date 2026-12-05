import numpy as np
import pandas as pd

from quant.research import daily_lane as dl
from quant.research.ledger import LEGACY_VARIANTS, Ledger
from quant.research.promotion import evaluate_promotion, promotion_problems, write_decision
from tests.unit.test_parity import synthetic_h4


def h4():
    return {"BTCIDR": synthetic_h4(11, days=500), "ETHIDR": synthetic_h4(12, days=500)}


def test_hypotheses_are_declared_before_results_and_add_exactly_three_trials(tmp_path):
    lg = Ledger(tmp_path / "l.db")
    rep = dl.run_lane(h4(), lg)
    rows = lg.rows()
    assert len(rows) == 3 and rep["n_trials_after"] == LEGACY_VARIANTS + 3
    assert all(r["declared_at"] <= r["recorded_at"] for r in rows)
    dl.run_lane(h4(), lg)                                  # re-running is free
    assert lg.n_trials() == LEGACY_VARIANTS + 3


def test_signals_have_no_lookahead():
    full = h4()
    cut = {s: df.iloc[:2000] for s, df in full.items()}
    for hyp in dl.HYPOTHESES:
        a = dl.build_frames(full, hyp)["BTCIDR"]["signal"].iloc[:1990].to_numpy()
        b = dl.build_frames(cut, hyp)["BTCIDR"]["signal"].iloc[:1990].to_numpy()
        assert (a == b).all(), hyp


def test_no_position_is_held_longer_than_one_day():
    for v in dl.declared_variants():
        res, _ = dl.run_variant(h4(), v)
        if len(res.trades):
            held = (res.trades["exit_time"] - res.trades["entry_time"]).max()
            assert held <= (dl.HOLD_BARS + 1) * 14_400, v.name


def test_random_walk_is_rejected(tmp_path):
    rng = np.random.default_rng(5)
    def walk(seed):
        d = synthetic_h4(seed, days=500)
        r = np.random.default_rng(seed).normal(0, 0.012, len(d))
        c = 1e6 * np.exp(np.cumsum(r))
        d["close"] = c; d["open"] = np.r_[c[0], c[:-1]]
        d["high"] = np.maximum(d["open"], c) * 1.002; d["low"] = np.minimum(d["open"], c) * 0.998
        return d
    rep = dl.run_lane({"BTCIDR": walk(1), "ETHIDR": walk(2)}, Ledger(tmp_path / "l.db"))
    assert rep["eligible_for_paper"] == [] and rng is not None


def test_unknown_hypothesis_raises():
    import pytest
    with pytest.raises(ValueError):
        dl.build_frames(h4(), "moon_phase")


# ---------------- promotion gate ----------------
GOOD = dict(paper_days=31, paper_trades=[{"r": 0.4}] * 12, model_slippage_pct=0.1, realized_slippage_pct=0.12,
            critical_incidents=0)


def test_gate_passes_only_when_every_check_passes():
    assert evaluate_promotion(**GOOD)["passed"]
    for k, bad in (("paper_days", 10), ("paper_trades", [{"r": -0.2}] * 12), ("paper_trades", [{"r": 1}] * 3),
                   ("realized_slippage_pct", 0.2), ("realized_slippage_pct", None), ("critical_incidents", 1)):
        assert not evaluate_promotion(**{**GOOD, k: bad})["passed"], k


def test_passing_the_gate_is_not_enough_without_owner_approval_and_it_expires(tmp_path):
    p = tmp_path / "PROMOTION.json"
    d = evaluate_promotion(**GOOD)
    write_decision(p, d)
    assert promotion_problems(p) == ["owner has not approved"]
    d["approved_by_owner"] = True                          # the owner edits the file by hand
    write_decision(p, d)
    assert promotion_problems(p) == []
    assert "older than 14 days" in promotion_problems(p, now=d["evaluated_at"] + 15 * 86400)[0]
    assert promotion_problems(tmp_path / "missing.json")


def test_failed_gate_blocks_even_if_owner_approved(tmp_path):
    p = tmp_path / "P.json"
    d = evaluate_promotion(**{**GOOD, "critical_incidents": 2})
    d["approved_by_owner"] = True
    write_decision(p, d)
    assert any("zero_critical_incidents" in x for x in promotion_problems(p))
    assert pd is not None
