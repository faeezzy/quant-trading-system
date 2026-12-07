"""Cross-platform exclusive file lock (fcntl on Linux/macOS, msvcrt on Windows).

Why: the watchdog, the daily job and the paper job all read-modify-write one sqlite state row; only one may do so at a
time. The lock is released by the OS if the process dies, so a crash can never leave it stuck.
"""
from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

if sys.platform == "win32":
    import msvcrt

    def _try_lock(fh) -> bool:
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def _unlock(fh) -> None:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(fh) -> bool:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def _unlock(fh) -> None:
        fcntl.flock(fh, fcntl.LOCK_UN)


@contextmanager
def file_lock(path: str | Path, blocking: bool = True, poll_s: float = 0.2) -> Iterator[bool]:
    """Yields True when the lock is held. With blocking=False, yields False immediately if someone else holds it."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a+") as fh:
        got = _try_lock(fh)
        while not got and blocking:
            time.sleep(poll_s)
            got = _try_lock(fh)
        try:
            yield got
        finally:
            if got:
                _unlock(fh)
