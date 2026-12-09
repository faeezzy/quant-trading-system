"""Phase 3: evaluate the three pre-declared daily hypotheses on real 4H candles (needs scripts.backfill first).

Run:  python -m scripts.research_daily_lane
Output: stdout + reports/daily_lane_<UTC>.json. Declares into data/research_ledger.db BEFORE running (re-runs are free; any
parameter change is a new trial and raises the multiple-testing penalty).
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

from quant.data.frames import load_frame
from quant.database.candle_store import CandleStore
from quant.research.daily_lane import SYMBOLS, run_lane
from quant.research.ledger import Ledger
from scripts.broker_factory import ROOT


def main() -> int:
    store = CandleStore(ROOT / "data" / "historical" / "candles.db")
    h4 = {s: load_frame(store, s, "240") for s in SYMBOLS}
    if any(df.empty for df in h4.values()):
        print("no 4H candles: run  python -m scripts.backfill  first")
        return 1
    rep = run_lane(h4, Ledger(ROOT / "data" / "research_ledger.db"))
    for k, r in rep["results"].items():
        m = r["metrics"]
        print(f"{k:<16} trades={m['trades']:<4} expR={m.get('expectancy_r')} PF={m.get('profit_factor')} "
              f"fees_x2 expR={r['stress']['fees_x2']['expR']}  -> {r['verdict']}")
    print(f"trials so far (incl. legacy): {rep['n_trials_after']}; eligible for paper: {rep['eligible_for_paper'] or 'NONE'}")
    out = ROOT / "reports" / f"daily_lane_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, default=str))
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
