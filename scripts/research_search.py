"""Wide indicator-combination search with a locked, single-use holdout (see quant/research/search.py).

Run:  python -m scripts.research_search
It evaluates the holdout ONCE for this data window; running it again on the same window is refused on purpose.
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

from quant.data.frames import load_frame
from quant.database.candle_store import CandleStore
from quant.research.ledger import Ledger
from quant.research.search import HoldoutAlreadyUsed, run_from_h4
from scripts.broker_factory import ROOT

SYMBOLS = ["BTCIDR", "ETHIDR"]


def main() -> int:
    store = CandleStore(ROOT / "data" / "historical" / "candles.db")
    h4 = {s: load_frame(store, s, "240") for s in SYMBOLS}
    if any(df.empty for df in h4.values()):
        print("no 4H candles: run  python -m scripts.backfill  first")
        return 1
    try:
        rep = run_from_h4(h4, Ledger(ROOT / "data" / "research_ledger.db"))
    except HoldoutAlreadyUsed as e:
        print(f"REFUSED: {e}")
        return 2
    print(f"combinations tried: {rep['n_combinations_tried']} (eligible on train: {rep['n_eligible']})")
    print(f"train ends {rep['train_end']} | holdout starts {rep['holdout_start']}")
    print(f"best train Sharpe on RANDOM data (luck level): {rep['null_best_train_sharpe']}")
    if "chosen" in rep:
        c, h = rep["chosen"], rep["holdout"]
        print(f"chosen: {c['combo']} [{c['mode']}] train Sharpe {c['train_sharpe']} maxDD {c['train_maxdd']}%")
        print(f"HOLDOUT ({h['days']} days): CAGR {h['stats']['cagr_pct']}% maxDD {h['stats']['max_dd_pct']}% "
              f"Sharpe {h['sharpe']} p(mean<=0) {h['p_mean_le_0']} | fees x2 CAGR {h['fees_x2']['cagr_pct']}%")
        print(f"buy&hold same period: CAGR {h['buy_and_hold']['cagr_pct']}% maxDD {h['buy_and_hold']['max_dd_pct']}%")
        print(f"checks: {rep['checks']}")
    else:
        print(rep["why"])
    print(f"VERDICT: {rep['verdict']}")
    out = ROOT / "reports" / f"search_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, default=str))
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
