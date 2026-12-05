"""Broker interface shared by PaperBroker and IndodaxLiveBroker, so the runner never knows which one it drives."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Broker(ABC):
    state: dict[str, Any]

    @property
    @abstractmethod
    def position(self) -> dict | None: ...

    @abstractmethod
    def buy(self, symbol: str, ask: float, atr: float, reason: str, now_ts: float | None = None) -> dict | None: ...

    @abstractmethod
    def sell(self, bid: float, reason: str, now_ts: float | None = None) -> dict | None: ...

    @abstractmethod
    def mark(self, bid: dict[str, float]) -> float: ...

    @abstractmethod
    def enforce_halt(self, bid: dict[str, float]) -> dict | None: ...

    @abstractmethod
    def set_last_decision_day(self, day_ts: int) -> None: ...

    @abstractmethod
    def reload(self) -> None: ...

    @abstractmethod
    def event(self, level: str, msg: str) -> None: ...

    @abstractmethod
    def equity(self, bid: dict[str, float]) -> float: ...
