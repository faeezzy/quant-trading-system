"""Paper trading runner CLI — thin wrapper around quant.runners.paper (kept for cron/README compatibility).

Run every hour (cron), e.g.:   5 * * * *  cd ~/quant-trading-system && .venv/bin/python -m scripts.paper_trade
(Phase 4 replaces the hourly cron with a watchdog daemon for stops + one idempotent daily job.)
"""
from __future__ import annotations

import csv
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv

from quant.core.filelock import file_lock
from quant.core.logging_setup import setup_logging
from quant.data.collectors.indodax_public import ExchangeError, IndodaxPublicClient
from quant.database.candle_store import CandleStore
from quant.execution.paper_broker import PaperBroker
from quant.runners.paper import build_paper_config, run_once
from quant.signals.decision import decide  # noqa: F401  (re-exported: tests and older callers import it from here)

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    load_dotenv(ROOT / ".env")
    if os.environ.get("TRADING_MODE", "paper") != "paper":
        print("refusing: TRADING_MODE is not 'paper'")
        return 3
    with file_lock(ROOT / "data" / "paper_trade.lock", blocking=False) as got:
        if not got:
            print("another paper_trade instance is running; exiting")
            return 0
        return _run()


def _run() -> int:
    setup_logging("WARNING", str(ROOT / "logs" / "paper_trade.log"))
    exch = yaml.safe_load((ROOT / "config" / "exchange.yaml").read_text())
    risk = yaml.safe_load((ROOT / "config" / "risk.yaml").read_text())
    client = IndodaxPublicClient.from_config(exch)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    try:
        cfg = build_paper_config(risk, exch, client.pairs())
    except ExchangeError as e:
        print(f"{ts} NO ACTION — cannot read exchange fees: {e}")
        return 2
    store = CandleStore(ROOT / "data" / "historical" / "candles.db")
    broker = PaperBroker(ROOT / "data" / "paper.db", cfg)

    rep = run_once(client=client, store=store, broker=broker, exch_cfg=exch)
    if rep.rc == 0 or rep.books:
        eq = broker.mark({s: float(m["bid"]) for s, m in rep.books.items()}) if rep.books else broker.equity({})
        p = broker.position
        line = {"ts": ts, "equity": round(eq), "cash": round(broker.state["cash"]),
                "position": p["symbol"] if p else "IDR", "entry": round(p["entry"]) if p else "",
                "stop": round(p["stop"]) if p else "", "target_today": rep.target or "IDR", "action": rep.action,
                "halted": broker.state["halted"],
                "spread_btc_pct": rep.books.get("BTCIDR", {}).get("spread_pct", ""),
                "spread_eth_pct": rep.books.get("ETHIDR", {}).get("spread_pct", "")}
        out = ROOT / "reports" / "paper_daily.csv"
        out.parent.mkdir(exist_ok=True)
        new = not out.exists()
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(line))
            if new:
                w.writeheader()
            w.writerow(line)
        print(f"{ts} [PAPER, UNVALIDATED] equity {eq:,.0f} | holding {line['position']} | "
              f"target {line['target_today']} | {rep.action}")
    else:
        print(f"{ts} {rep.action}")
    store.close()
    return rep.rc


if __name__ == "__main__":
    sys.exit(main())
