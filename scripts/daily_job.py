"""Idempotent daily decision job (run once per UTC day shortly after 00:00, e.g. 00:05). Stops are NOT its job:
the watchdog daemon owns them. Safe to run more than once: last_decision_day makes the second run a no-op.

  python -m scripts.daily_job --mode paper|live
Live mode needs all three gates (see quant/execution/guards.py) and a trade-enabled, no-withdraw API key.
"""
from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime

from dotenv import load_dotenv

from quant.core.logging_setup import setup_logging
from quant.data.collectors.indodax_public import IndodaxPublicClient
from quant.database.candle_store import CandleStore
from quant.execution.guards import GateClosed
from quant.runners.paper import run_once
from scripts.broker_factory import ROOT, broker_lock, build, load_cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["paper", "live"], default="paper")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    setup_logging("INFO", str(ROOT / "logs" / "daily_job.log"))
    exch, risk = load_cfg()
    pub = IndodaxPublicClient.from_config(exch)
    try:
        broker, _kill, _notifier = build(args.mode, pub, exch, risk)
    except GateClosed as e:
        print(f"REFUSING TO RUN: {e}")
        return 3
    store = CandleStore(ROOT / "data" / "historical" / "candles.db")
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    with broker_lock():
        broker.reload()
        rep = run_once(client=pub, store=store, broker=broker, exch_cfg=exch)
    print(f"{ts} [{args.mode.upper()}] action={rep.action} target={rep.target or 'IDR'} rc={rep.rc}")
    store.close()
    return rep.rc


if __name__ == "__main__":
    sys.exit(main())
