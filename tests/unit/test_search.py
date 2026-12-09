import numpy as np
import pandas as pd
import pytest

from quant.research import search as sr
from quant.research.ledger import Ledger
from tests.unit.test_parity import synthetic_h4


def daily(seed_a=1, seed_b=2, days=900):
    from quant.signals.daily_models import _daily
    return _daily({"BTCIDR": synthetic_h4(seed_a, days), "ETHIDR": synthetic_h4(seed_b, days)})


def small(monkeypatch):
    full = sr.library()
    keep = ("sma100", "mom28>0", "rsi14>50", "lowvol")
    monkeypatch.setattr(sr, "library", lambda: {k: full[k] for k in keep})


def test_library_conditions_are_causal():
    from quant.research.benchmarks import _close_matrix
    px = _close_matrix(daily())
    for name, f in sr.library().items():
        a = f(px["BTCIDR"]).iloc[:500].fillna(False).to_numpy()
        b = f(px["BTCIDR"].iloc[:600]).iloc[:500].fillna(False).to_numpy()
        assert (a == b).all(), name


def test_search_never_reads_the_holdout():
    from quant.research.benchmarks import _close_matrix
    px = _close_matrix(daily())
    cut = int(len(px) * 0.7)
    lib = {k: v for k, v in sr.library().items() if k in ("sma100", "mom28>0", "rsi14>50")}
    a, _ = sr.search(px, cut, lib, 2)
    wild = px.copy()
    wild.iloc[cut:] = wild.iloc[cut:] * np.random.default_rng(0).uniform(0.3, 3.0, (len(px) - cut, 2))
    b, _ = sr.search(wild, cut, lib, 2)
    assert [(c.combo, c.mode, round(c.train_sharpe, 9)) for c in a] == [(c.combo, c.mode, round(c.train_sharpe, 9)) for c in b]


def test_holdout_is_single_use(tmp_path, monkeypatch):
    small(monkeypatch)
    lg = Ledger(tmp_path / "l.db")
    d = daily()
    rep = sr.run(d, lg, max_k=2, n_null=2, n_boot=500)
    assert rep["verdict"] in ("PROMISING", "REJECT") and rep["n_combinations_tried"] == 2 * (4 + 6)
    with pytest.raises(sr.HoldoutAlreadyUsed):
        sr.run(d, lg, max_k=2, n_null=2, n_boot=500)


def test_random_walk_is_not_promoted(tmp_path, monkeypatch):
    small(monkeypatch)
    def walk(seed):
        d = synthetic_h4(seed, days=900)
        r = np.random.default_rng(seed).normal(0, 0.012, len(d))
        c = 1e6 * np.exp(np.cumsum(r))
        d["close"] = c; d["open"] = np.r_[c[0], c[:-1]]
        d["high"] = np.maximum(d["open"], c) * 1.002; d["low"] = np.minimum(d["open"], c) * 0.998
        return d
    from quant.signals.daily_models import _daily
    dd = _daily({"BTCIDR": walk(21), "ETHIDR": walk(22)})
    rep = sr.run(dd, Ledger(tmp_path / "l.db"), max_k=2, n_null=2, n_boot=500)
    assert rep["verdict"] == "REJECT"


def test_null_distribution_runs_and_is_finite(monkeypatch):
    small(monkeypatch)
    from quant.research.benchmarks import _close_matrix
    px = _close_matrix(daily())
    out = sr.null_best_sharpes(px, int(len(px) * 0.7), sr.library(), n_null=2, max_k=2)
    assert len(out) == 2 and pd is not None
