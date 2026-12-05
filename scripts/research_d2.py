"""D2 research on the long INDODAX history: parity vs legacy execution, cooldown, sizing table, benchmarks, cost stress.

Run (needs data/historical/candles.db from scripts.backfill / fetch_research_data):
    python -m scripts.research_d2 [--db path] [--ledger data/research_ledger.db]
Output: stdout table + reports/research_d2_<UTC>.json and .md. No network, no orders.
Every variant is declared in the ledger before it runs; the printed p-value is adjusted for ALL variants ever tried.
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from quant.data.frames import load_frame
from quant.database.candle_store import CandleStore
from quant.research.d2 import full_report, to_markdown
from quant.research.ledger import Ledger

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "historical" / "candles.db"))
    ap.add_argument("--ledger", default=str(ROOT / "data" / "research_ledger.db"))
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "exchange.yaml").read_text())
    store = CandleStore(a.db)
    symbols = [m["symbol"] for m in cfg["markets"]]
    h4 = {s: load_frame(store, s, "240") for s in symbols if store.bounds(s, "240")[2] > 0}
    if len(h4) != len(symbols):
        print(f"missing 4H data for {sorted(set(symbols) - set(h4))}: run python -m scripts.backfill first")
        return 1
    ledger = Ledger(a.ledger)
    rep = full_report(h4, ledger)
    stamp = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / f"research_d2_{stamp}.json").write_text(json.dumps(rep, indent=2, default=str))
    md = to_markdown(rep)
    (out / f"research_d2_{stamp}.md").write_text(md)
    print(md)
    print(f"report: {out / f'research_d2_{stamp}.md'}")
    ledger.close()
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
