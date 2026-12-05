"""Shared wiring for the watchdog and the daily job: build the right broker for --mode, with every live gate checked.

Paper mode never imports a trade client. Live mode refuses to start unless all three gates are open AND the API key
has trading enabled with withdrawal disabled (check_permissions).
"""
from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

import yaml

from quant.data.collectors.indodax_private import IndodaxPrivateReadClient, check_permissions
from quant.data.collectors.indodax_public import ExchangeError, IndodaxPublicClient
from quant.data.collectors.indodax_trade import IndodaxTradeClient
from quant.execution.base import Broker
from quant.execution.guards import GateClosed, KillSwitch, LiveLimits, require_live
from quant.execution.live_broker import IndodaxLiveBroker, LiveConfig
from quant.execution.paper_broker import PaperBroker
from quant.notify import TelegramNotifier
from quant.research.promotion import promotion_problems
from quant.runners.paper import build_paper_config

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def broker_lock():
    """One process at a time may read-modify-write broker state (watchdog cycle vs daily job)."""
    (ROOT / "data").mkdir(exist_ok=True)
    with open(ROOT / "data" / "broker.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def load_cfg() -> tuple[dict, dict]:
    return (yaml.safe_load((ROOT / "config" / "exchange.yaml").read_text()),
            yaml.safe_load((ROOT / "config" / "risk.yaml").read_text()))


def build(mode: str, pub: IndodaxPublicClient, exch: dict, risk: dict) -> tuple[Broker, KillSwitch, TelegramNotifier]:
    kill = KillSwitch(ROOT / "config" / "KILL")
    notifier = TelegramNotifier()
    if mode == "paper":
        if os.environ.get("TRADING_MODE", "paper") != "paper":
            raise GateClosed("mode=paper but TRADING_MODE is not 'paper'")
        return PaperBroker(ROOT / "data" / "paper.db", build_paper_config(risk, exch, pub.pairs())), kill, notifier
    if mode != "live":
        raise ValueError(f"unknown mode {mode!r}")
    require_live(confirm_file=ROOT / "config" / "LIVE_CONFIRMED")
    problems = promotion_problems(ROOT / "config" / "PROMOTION.json")
    if problems:
        raise GateClosed("promotion gate: " + "; ".join(problems))
    base = exch["endpoints"]["tapi_v2_public_base"]
    clock = lambda: pub.server_time()["server_time"]          # noqa: E731
    read = IndodaxPrivateReadClient(base=base, server_time_ms=clock)
    lim = LiveLimits(**(risk.get("live") or {}))
    trade = IndodaxTradeClient(base=base, max_order_idr=lim.max_order_idr, server_time_ms=clock)
    read.sync_clock()
    trade.sync_clock()
    acct = read.account()
    violations = check_permissions(acct, allow_trade=True)
    if violations or acct.get("canTrade") is not True:
        raise GateClosed("API key unsafe or trading disabled: " + "; ".join(violations or ["canTrade is not true"]))
    pairs = pub.pairs()
    measured = (exch.get("fees") or {}).get("measured_taker_effective_pct")
    fee = max(float(next(p for p in pairs if p.get("id") == "btc_idr").get("trade_fee_percent", 0.3)), measured or 0.0) \
        if any(p.get("id") == "btc_idr" for p in pairs) else (measured or 0.3)
    cfg = LiveConfig(limits=lim, taker_fee_pct=fee, confirm_file=str(ROOT / "config" / "LIVE_CONFIRMED"),
                     cooldown_days_after_stop=risk.get("cooldown_days_after_stop", 0))
    broker = IndodaxLiveBroker(ROOT / "data" / "live.db", trade, read, cfg, kill=kill, notify=notifier)
    return broker, kill, notifier


__all__ = ["build", "broker_lock", "load_cfg", "ExchangeError"]
