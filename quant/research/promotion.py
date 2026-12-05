"""Paper -> live promotion gate. A strategy goes live only if EVERY check passes AND the owner signs it off by hand.

Checks (from the approved plan):
  1. >= 30 days of paper history
  2. positive net expectancy in R over closed paper trades (at least `min_trades`)
  3. realized slippage <= 1.5x the model's slippage (measured by the owner's minimum-size smoke test; None = FAIL)
  4. zero kill-switch / CRITICAL incidents in the paper period
  5. explicit owner approval, recorded by the owner editing the decision file (the code never sets it)
The decision file is re-validated at every live start-up and expires, so an old pass cannot arm a changed system.
Tests: tests/unit/test_daily_lane.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

MAX_AGE_S = 14 * 86400


def evaluate_promotion(*, paper_days: float, paper_trades: list[dict], model_slippage_pct: float,
                       realized_slippage_pct: float | None, critical_incidents: int, min_days: float = 30,
                       min_trades: int = 10) -> dict[str, Any]:
    rs = [float(t["r"]) for t in paper_trades if t.get("r") is not None]
    exp_r = sum(rs) / len(rs) if rs else None
    checks = {
        "paper_days>=30": paper_days >= min_days,
        f"closed_trades>={min_trades}": len(rs) >= min_trades,
        "net_expR>0": exp_r is not None and exp_r > 0,
        "slippage<=1.5x_model": realized_slippage_pct is not None and realized_slippage_pct <= 1.5 * model_slippage_pct,
        "zero_critical_incidents": critical_incidents == 0,
    }
    return {"checks": checks, "passed": all(checks.values()), "expR": exp_r, "n_trades": len(rs),
            "paper_days": paper_days, "evaluated_at": time.time(), "approved_by_owner": False,
            "note": "To promote: review this file, then set approved_by_owner to true BY HAND. Code never does."}


def write_decision(path: str | Path, decision: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(decision, indent=2))


def promotion_problems(path: str | Path, now: float | None = None) -> list[str]:
    """Empty list = live may start. Otherwise the reasons it may not."""
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return [f"no valid promotion decision at {path}"]
    now = time.time() if now is None else now
    out = []
    if not d.get("passed"):
        failed = [k for k, v in (d.get("checks") or {}).items() if not v]
        out.append("gate not passed: " + ", ".join(failed or ["unknown"]))
    if d.get("approved_by_owner") is not True:
        out.append("owner has not approved")
    if now - float(d.get("evaluated_at", 0)) > MAX_AGE_S:
        out.append("decision is older than 14 days; re-run the check")
    return out
