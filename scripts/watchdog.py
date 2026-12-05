"""Stop watchdog daemon. Run under systemd (deploy/quant-watchdog.service), not cron.

  python -m scripts.watchdog --mode paper            # default; safe
  python -m scripts.watchdog --mode live             # needs all three live gates + a trade-enabled, no-withdraw key
Every cycle (default 15 s): reconcile -> read bid -> sell if the stop is hit or the kill switch is on -> heartbeat.
Heartbeat: data/watchdog_heartbeat.json (alert if older than ~2 minutes).
Kill switch: `touch config/KILL` flattens any open position and blocks entries until the file is removed.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from quant.core.logging_setup import setup_logging
from quant.data.collectors.indodax_public import ExchangeError, IndodaxPublicClient
from quant.execution.guards import GateClosed
from quant.runners.paper import SYMBOLS
from quant.runners.watchdog import WatchdogState, cycle
from scripts.broker_factory import ROOT, broker_lock, build, load_cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["paper", "live"], default="paper")
    ap.add_argument("--interval", type=float, default=15.0, help="seconds between cycles (10-30 recommended)")
    ap.add_argument("--once", action="store_true", help="run a single cycle and exit (for testing)")
    args = ap.parse_args()
    if not 5 <= args.interval <= 60:
        print("interval must be between 5 and 60 seconds")
        return 2
    load_dotenv(ROOT / ".env")
    setup_logging("INFO", str(ROOT / "logs" / "watchdog.log"))
    exch, risk = load_cfg()
    pub = IndodaxPublicClient.from_config(exch)
    try:
        broker, kill, notifier = build(args.mode, pub, exch, risk)
    except GateClosed as e:
        print(f"REFUSING TO START: {e}")
        return 3

    def fetch_bids() -> dict[str, float]:
        """Bids only, sanity-checked but NOT spread-gated: a wide spread in a crash is exactly when the stop must fire."""
        bid: dict[str, float] = {}
        for sym in SYMBOLS:
            b = pub.book_ticker(sym)
            bp, ap = float(b["bidPrice"]), float(b["askPrice"])
            if not (bp > 0 and ap > 0 and bp <= ap):
                raise ExchangeError(f"{sym} book not sane (bid {bp}, ask {ap})")
            bid[sym] = bp
        return bid

    st = WatchdogState()
    hb = Path(ROOT / "data" / "watchdog_heartbeat.json")
    print(f"watchdog started: mode={args.mode} interval={args.interval}s")
    while True:
        with broker_lock():
            cycle(broker, fetch_bids, kill, st, heartbeat=hb, notify=notifier)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
