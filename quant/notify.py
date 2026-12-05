"""Telegram alerts. Silent no-op when not configured; never raises into trading code.

Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID. The token never appears in logs or repr.
"""
from __future__ import annotations

import logging
import os

import requests

log = logging.getLogger(__name__)


class TelegramNotifier:
    def __init__(self, token: str | None = None, chat_id: str | None = None, session=None, timeout: float = 5.0):
        self._token = token if token is not None else os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self._chat = chat_id if chat_id is not None else os.environ.get("TELEGRAM_CHAT_ID", "")
        self.session = session or requests.Session()
        self.timeout = timeout

    def __repr__(self) -> str:
        return f"TelegramNotifier(configured={self.configured})"

    @property
    def configured(self) -> bool:
        return bool(self._token and self._chat)

    def __call__(self, text: str) -> bool:
        if not self.configured:
            log.warning("alert not sent (Telegram not configured): %s", text)
            return False
        try:
            r = self.session.post(f"https://api.telegram.org/bot{self._token}/sendMessage",
                                  data={"chat_id": self._chat, "text": text[:3500]}, timeout=self.timeout)
            return r.status_code == 200
        except requests.RequestException as e:
            log.warning("telegram send failed: %s", type(e).__name__)   # type only: URL contains the token
            return False
