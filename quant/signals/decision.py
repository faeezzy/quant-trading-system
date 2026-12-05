"""Daily decision logic shared by the paper/live runner and the parity tests.

`decide` is the single place that turns the last COMPLETE daily bar into a target position. The backtest engine
consumes the same `signal` / `exit_signal` columns, and `replay` walks history one day at a time through `decide`,
so tests can prove the runner and the backtester produce identical trades (see tests/unit/test_parity.py).
"""
from __future__ import annotations

from typing import Any

import pandas as pd

DAY = 86400


def decide(frames: dict[str, pd.DataFrame], held: str | None) -> tuple[str | None, int, dict[str, float]]:
    """Return (target symbol or None, day_ts of the last complete daily bar, atr by symbol)."""
    last_day = min(int(f["open_time"].iloc[-1]) for f in frames.values())
    rows = {s: f[f["open_time"] == last_day].iloc[0] for s, f in frames.items()}
    atrs = {s: float(r["atr"]) for s, r in rows.items()}
    if held and bool(rows[held]["exit_signal"]):
        held = None
    if held:
        return held, last_day, atrs
    for s in frames:
        if bool(rows[s]["signal"]):
            return s, last_day, atrs
    return None, last_day, atrs


def expected_last_day(now_s: int) -> int:
    """open_time of the most recent COMPLETE UTC day (yesterday 00:00 UTC)."""
    return (now_s // DAY) * DAY - DAY


def is_fresh(day_ts: int, now_s: int) -> bool:
    """True only when the decision day is exactly the latest complete day.

    A missing 4H bar makes `resample_daily` drop that whole day, which would silently leave the runner deciding
    on yesterday-minus-one data. Fail closed instead: no fresh day, no daily decision.
    """
    return day_ts == expected_last_day(now_s)


def replay(frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Walk history one complete day at a time through `decide`; returns enter/exit events (no stops, no costs)."""
    syms = list(frames)
    n = len(frames[syms[0]])
    held: str | None = None
    events: list[dict[str, Any]] = []
    for i in range(n):
        view = {s: f.iloc[: i + 1] for s, f in frames.items()}
        target, day, _ = decide(view, held)
        if held and target != held:
            events.append({"day": day, "action": "exit", "symbol": held})
            held = None
        if held is None and target:
            events.append({"day": day, "action": "enter", "symbol": target})
            held = target
    return events
