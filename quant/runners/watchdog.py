"""Watchdog: the synthetic stop that INDODAX cannot provide natively.

Purpose:  every N seconds (10-30) read the live bid and, if the open position's stop is hit (or the kill switch is
          engaged), fire a MARKET sell. Replaces the hourly cron as the stop mechanism: the daily D2 decision stays
          a separate idempotent job (run_once at 00:05 UTC).
Behaviour:
  * one cycle = recover/reconcile -> fetch bids -> stop/kill check -> heartbeat file
  * books unavailable: cannot act. We count consecutive failures and alert LOUDLY once they pass a threshold while
    a position is open, because a silent watchdog is the exact failure that makes a stop worthless.
  * the heartbeat file (mtime + JSON) is what an external monitor / systemd timer should check.
Run:      python -m scripts.watchdog --mode paper|live   (see scripts/watchdog.py and deploy/quant-watchdog.service)
Tests:    tests/unit/test_watchdog.py
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from quant.data.collectors.indodax_public import ExchangeError
from quant.execution.base import Broker
from quant.execution.guards import KillSwitch

log = logging.getLogger(__name__)


@dataclass
class WatchdogState:
    consecutive_failures: int = 0
    alerted_blind: bool = False
    cycles: int = 0
    last_action: str = "none"
    notes: list[str] = field(default_factory=list)


def cycle(broker: Broker, fetch_bids, kill: KillSwitch, st: WatchdogState, *, heartbeat: Path | None = None,
          notify=None, blind_alert_after: int = 6, now: float | None = None) -> WatchdogState:
    """One watchdog pass. Never raises for exchange/data problems: it records them and keeps running."""
    ts = time.time() if now is None else now
    st.cycles += 1
    st.last_action = "none"
    broker.reload()                        # another process (daily job) may have changed state since last cycle
    recover = getattr(broker, "recover", None)
    if recover:
        try:
            issues = recover()
            if issues:
                st.notes = issues
        except ExchangeError as e:
            broker.event("ERROR", f"reconciliation failed: {e}")
    try:
        bid = fetch_bids()
    except ExchangeError as e:
        st.consecutive_failures += 1
        broker.event("WARN", f"watchdog blind ({st.consecutive_failures}): {e}")
        if broker.position and st.consecutive_failures >= blind_alert_after and not st.alerted_blind:
            st.alerted_blind = True
            msg = f"WATCHDOG BLIND for {st.consecutive_failures} cycles with an open position — stop is NOT being watched"
            broker.event("WARN", msg)          # WARN: the explicit notify below is the single alert (no double send)
            log.critical(msg)
            if notify:
                notify(msg)
        _beat(heartbeat, ts, st, broker, ok=False)
        return st
    st.consecutive_failures, st.alerted_blind = 0, False

    pos = broker.position
    if pos and pos["symbol"] in bid:
        px = bid[pos["symbol"]]
        if kill.engaged():
            res = broker.sell(px, "kill_switch")
            st.last_action = f"kill_switch_sell:{bool(res)}"
        elif px <= pos["stop"]:
            res = broker.sell(px, "stop")
            st.last_action = f"stop_sell:{bool(res)}"
            broker.event("INFO", f"WATCHDOG STOP {res}")
    broker.mark(bid)
    _beat(heartbeat, ts, st, broker, ok=True)
    return st


def _beat(path: Path | None, ts: float, st: WatchdogState, broker: Broker, ok: bool) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pos = broker.position
    path.write_text(json.dumps({"ts": ts, "ok": ok, "cycles": st.cycles, "failures": st.consecutive_failures,
                                "position": pos["symbol"] if pos else None, "halted": broker.state.get("halted"),
                                "last_action": st.last_action}))


def heartbeat_age(path: Path, now: float | None = None) -> float | None:
    """Seconds since the last heartbeat; None if there is none. For external monitors."""
    try:
        return (time.time() if now is None else now) - json.loads(path.read_text())["ts"]
    except (OSError, ValueError, KeyError):
        return None


def run_forever(broker: Broker, fetch_bids, kill: KillSwitch, *, interval_s: float = 15.0, heartbeat: Path | None = None,
                notify=None, sleep=time.sleep, max_cycles: int | None = None) -> WatchdogState:
    st = WatchdogState()
    while max_cycles is None or st.cycles < max_cycles:
        try:
            cycle(broker, fetch_bids, kill, st, heartbeat=heartbeat, notify=notify)
        except Exception:                      # the loop must survive anything; the error is logged and alerted
            log.exception("watchdog cycle crashed")
            if notify:
                notify("watchdog cycle crashed; see logs")
        sleep(interval_s)
    return st
