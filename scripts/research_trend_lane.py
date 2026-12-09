"""Evaluate the SMA100 trend-hold lane on real 4H candles (needs scripts.backfill first). Declares into the shared ledger.

Run:  python -m scripts.research_trend_lane
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

from quant.data.frames import load_frame
from quant.database.candle_store import CandleStore
from quant.research.ledger import Ledger
from quant.research.trend_lane import run_lane
from scripts.broker_factory import ROOT

SYMBOLS = ["BTCIDR", "ETHIDR"]


def main() -> int:
    store = CandleStore(ROOT / "data" / "historical" / "candles.db")
    h4 = {s: load_frame(store, s, "240") for s in SYMBOLS}
    if any(df.empty for df in h4.values()):
        print("no 4H candles: run  python -m scripts.backfill  first")
        return 1
    rep = run_lane(h4, Ledger(ROOT / "data" / "research_ledger.db"))
    for k, r in rep["results"].items():
        s, b, x = r["stats"], r["buy_and_hold"], r["fees_x2"]
        print(f"{k}: CAGR {s['cagr_pct']}% | maxDD {s['max_dd_pct']}% | Sharpe {s['sharpe']} | in market {r['time_in_market_pct']}%")
        print(f"   buy&hold: CAGR {b['cagr_pct']}% maxDD {b['max_dd_pct']}% | fees x2 CAGR {x['cagr_pct']}%")
        print(f"   Sharpe H1/H2 {r['sharpe_halves']} | p by block {r['p_by_block']} | adjusted p {r['p_adj_sidak']} "
              f"(trials {r['n_trials']})")
        print(f"   checks {r['checks']}  -> {r['verdict']}")
    print(f"eligible for paper: {rep['eligible_for_paper'] or 'NONE'}")
    out = ROOT / "reports" / f"trend_lane_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, default=str))
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
