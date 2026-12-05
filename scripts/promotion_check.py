"""Evaluate the paper -> live gate from data/paper.db and write config/PROMOTION.json (approved_by_owner stays false).

  python -m scripts.promotion_check --realized-slippage-pct 0.12
--realized-slippage-pct comes from YOUR minimum-size smoke test (average of (fill/ask - 1) on real orders).
Omit it and the slippage check fails: paper fills cannot prove live slippage.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time

from quant.research.promotion import evaluate_promotion, write_decision
from scripts.broker_factory import ROOT, load_cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--realized-slippage-pct", type=float, default=None)
    ap.add_argument("--model-slippage-pct", type=float, default=0.1)
    args = ap.parse_args()
    db = ROOT / "data" / "paper.db"
    if not db.exists():
        print("no data/paper.db: run the paper job first")
        return 1
    con = sqlite3.connect(db)
    state = json.loads(con.execute("SELECT json FROM paper_state WHERE id=1").fetchone()[0])
    trades = [{"r": r} for (r,) in con.execute("SELECT r FROM paper_trades WHERE side='SELL' AND r IS NOT NULL")]
    crit = con.execute("SELECT COUNT(*) FROM paper_events WHERE level='CRITICAL'").fetchone()[0]
    created = state.get("created")
    from datetime import datetime
    days = (time.time() - datetime.fromisoformat(created).timestamp()) / 86400 if created else 0.0
    load_cfg()
    d = evaluate_promotion(paper_days=days, paper_trades=trades, model_slippage_pct=args.model_slippage_pct,
                           realized_slippage_pct=args.realized_slippage_pct, critical_incidents=int(crit))
    write_decision(ROOT / "config" / "PROMOTION.json", d)
    for k, v in d["checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"passed={d['passed']} expR={d['expR']} trades={d['n_trades']} days={days:.1f}")
    print("Owner approval is NOT set. To promote, edit config/PROMOTION.json and set approved_by_owner to true yourself.")
    return 0 if d["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
