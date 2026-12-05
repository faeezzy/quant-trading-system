"""Persistent experiment ledger (replaces the hand-maintained PRIOR_VARIANTS counters).

Why: every variant tried is a draw from the garden of forking paths. The more you try, the better the best one
looks by luck alone. The ledger makes the count automatic, so reports can adjust for it.

Rules:
  * `declare` is called BEFORE a variant is evaluated; it records name, params and the declaration time.
  * Re-declaring the same (name, params) is NOT a new trial; changing any param IS.
  * `record` attaches the result afterwards. A row that was declared but never recorded still counts as a trial.
  * The 17 variants tested before the ledger existed (README, 2026-11-19) are carried as LEGACY_VARIANTS.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LEGACY_VARIANTS = 17

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    params_hash TEXT NOT NULL,
    params_json TEXT NOT NULL,
    hypothesis TEXT NOT NULL DEFAULT '',
    declared_at TEXT NOT NULL,
    recorded_at TEXT,
    metrics_json TEXT,
    verdict TEXT,
    UNIQUE (name, params_hash)
);
"""


def params_hash(params: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:16]


class Ledger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def declare(self, name: str, params: dict[str, Any], hypothesis: str = "") -> int:
        h = params_hash(params)
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO experiments (name, params_hash, params_json, hypothesis, declared_at) VALUES (?,?,?,?,?)",
                (name, h, json.dumps(params, sort_keys=True, default=str), hypothesis, datetime.now(UTC).isoformat(timespec="seconds")))
        row = self.conn.execute("SELECT id FROM experiments WHERE name=? AND params_hash=?", (name, h)).fetchone()
        return int(row[0])

    def record(self, exp_id: int, metrics: dict[str, Any], verdict: str) -> None:
        with self.conn:
            cur = self.conn.execute(
                "UPDATE experiments SET recorded_at=?, metrics_json=?, verdict=? WHERE id=?",
                (datetime.now(UTC).isoformat(timespec="seconds"), json.dumps(metrics, default=str), verdict, exp_id))
            if cur.rowcount != 1:
                raise KeyError(f"no experiment with id {exp_id}")

    def n_trials(self) -> int:
        """Total variants ever tried: legacy (pre-ledger) + distinct declared (name, params)."""
        (n,) = self.conn.execute("SELECT COUNT(*) FROM experiments").fetchone()
        return LEGACY_VARIANTS + int(n)

    def rows(self) -> list[dict[str, Any]]:
        cur = self.conn.execute("SELECT id, name, hypothesis, declared_at, recorded_at, verdict, params_json FROM experiments ORDER BY id")
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
