"""INDODAX Trade API V2 WRITE client: create and cancel orders ONLY.

Purpose:  the single module in the repo that can move money. Kept apart from the read client so the
          read-only guarantee of indodax_private.py stays true and testable.
Endpoints (official docs, Trade API V2):
  POST   /api/v2/order   form-urlencoded body, Sign = HMAC-SHA256(secret, body)
  DELETE /api/v2/order   parameters in the query string, same signature over the query
Safety:
  * allowlist of (method, path) pairs; withdraw/fiat/anything else raises PermissionError before sending
  * symbols restricted to an explicit set (default BTCIDR, ETHIDR); IDR quote only
  * hard per-order notional cap enforced HERE as well as in the broker (defence in depth)
  * POST is NEVER retried blindly. A timeout or 5xx after the request left the machine may mean the order
    exists, so we raise AmbiguousOrderError and the caller reconciles via get_order(origClientOrderId).
    Idempotency comes from newClientOrderId: a duplicate id is rejected by the exchange (-2010).
  * rejections (HTTP 4xx with an error code) are definitive: the order does not exist.
Tests:    tests/unit/test_trade_client.py  (fake session, fake credentials, no network)
"""
from __future__ import annotations

import logging
import os
import re
import time
from decimal import ROUND_DOWN, Decimal
from typing import Any
from urllib.parse import urlencode

import requests

from quant.data.collectors.indodax_private import sign
from quant.data.collectors.indodax_public import ExchangeError, IndodaxPublicClient

log = logging.getLogger(__name__)

WRITE_ENDPOINTS = frozenset({("POST", "/api/v2/order"), ("DELETE", "/api/v2/order")})
CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,36}$")
DEFAULT_SYMBOLS = frozenset({"BTCIDR", "ETHIDR"})


class AmbiguousOrderError(ExchangeError):
    """The request may or may not have reached the matching engine. Reconcile before doing anything else."""

    def __init__(self, msg: str, client_order_id: str):
        super().__init__(msg)
        self.client_order_id = client_order_id


class OrderRejected(ExchangeError):
    """The exchange definitively refused the order (it does not exist)."""


def quantize_down(value: float | Decimal | str, step: str | Decimal) -> Decimal:
    """Round DOWN to a multiple of `step` (never round a sell quantity up past what we hold)."""
    v, s = Decimal(str(value)), Decimal(str(step))
    if s <= 0:
        raise ValueError("step must be positive")
    return (v / s).to_integral_value(rounding=ROUND_DOWN) * s


def fmt(d: Decimal) -> str:
    """Plain decimal string, no exponent (the API does not accept 1E-8)."""
    s = format(d, "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


class IndodaxTradeClient:
    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        base: str = "https://api.indodax.com",
        timeout: float = 10.0,
        recv_window: int = 5000,
        max_order_idr: int = 50_000,
        allowed_symbols: frozenset[str] = DEFAULT_SYMBOLS,
        min_interval: float = 0.2,
        session: requests.Session | None = None,
        clock=time.time,
        sleep=time.sleep,
        server_time_ms=None,
    ) -> None:
        self._key = api_key if api_key is not None else os.environ.get("INDODAX_API_KEY", "")
        self._secret = api_secret if api_secret is not None else os.environ.get("INDODAX_API_SECRET", "")
        if not self._key or not self._secret:
            raise ValueError("INDODAX_API_KEY / INDODAX_API_SECRET not set (check .env)")
        self.base = base.rstrip("/")
        self.timeout, self.recv_window = timeout, recv_window
        self.max_order_idr = max_order_idr
        self.allowed_symbols = frozenset(s.upper() for s in allowed_symbols)
        self.min_interval = min_interval
        self.session = session or requests.Session()
        self._clock, self._sleep = clock, sleep
        self._server_time_ms = server_time_ms
        self._offset_ms = 0
        self._last_call: float | None = None

    def __repr__(self) -> str:
        return f"IndodaxTradeClient(base={self.base!r}, key=***{self._key[-4:]}, max_order_idr={self.max_order_idr})"

    # ---------- plumbing ----------
    def sync_clock(self) -> int:
        if self._server_time_ms:
            self._offset_ms = int(self._server_time_ms()) - int(self._clock() * 1000)
        return self._offset_ms

    def _now_ms(self) -> int:
        return int(self._clock() * 1000) + self._offset_ms

    def _throttle(self) -> None:
        now = self._clock()
        if self._last_call is not None:
            wait = self.min_interval - (now - self._last_call)
            if wait > 0:
                self._sleep(wait)
        self._last_call = self._clock()

    def _send(self, method: str, path: str, params: dict[str, Any], client_order_id: str) -> Any:
        if (method, path) not in WRITE_ENDPOINTS:
            raise PermissionError(f"{method} {path} is not in the trade allowlist")
        q = dict(params)
        q["timestamp"] = self._now_ms()
        q["recvWindow"] = self.recv_window
        qs = urlencode(q)
        headers = {"Accept": "application/json", "X-APIKEY": self._key, "Sign": sign(self._secret, qs)}
        self._throttle()
        try:
            if method == "POST":
                headers["Content-Type"] = "application/x-www-form-urlencoded"
                resp = self.session.post(f"{self.base}{path}", data=qs, headers=headers, timeout=self.timeout)
            else:
                resp = self.session.delete(f"{self.base}{path}?{qs}", headers=headers, timeout=self.timeout)
        except (requests.Timeout, requests.ConnectionError) as e:
            # The bytes may have left: do NOT retry, do NOT assume failure.
            log.error("order request outcome unknown", extra={"ctx": {"path": path, "cid": client_order_id,
                                                                       "error": type(e).__name__}})
            raise AmbiguousOrderError(f"{type(e).__name__} sending {method} {path}", client_order_id) from None
        if resp.status_code >= 500 or resp.status_code == 429:
            raise AmbiguousOrderError(f"HTTP {resp.status_code} from {method} {path}", client_order_id)
        try:
            return IndodaxPublicClient._parse(resp, path)
        except ExchangeError as e:
            if e.code is not None or (e.status and 400 <= e.status < 500):
                raise OrderRejected(str(e), status=e.status, code=e.code) from None
            raise AmbiguousOrderError(str(e), client_order_id) from None

    def _check_symbol(self, symbol: str) -> str:
        s = symbol.upper()
        if s not in self.allowed_symbols:
            raise PermissionError(f"symbol {symbol!r} is not in the allowed set {sorted(self.allowed_symbols)}")
        return s

    @staticmethod
    def _check_cid(cid: str) -> str:
        if not CLIENT_ID_RE.match(cid):
            raise ValueError(f"client order id {cid!r} must be 1-36 chars of [A-Za-z0-9_-]")
        return cid

    # ---------- orders ----------
    def buy_market_quote(self, symbol: str, quote_idr: int, client_order_id: str) -> dict:
        """MARKET BUY spending exactly `quote_idr` (docs: quoteOrderQty, int64, BUY MARKET only)."""
        sym, cid = self._check_symbol(symbol), self._check_cid(client_order_id)
        if int(quote_idr) != quote_idr or quote_idr <= 0:
            raise ValueError("quote_idr must be a positive whole number of IDR")
        if quote_idr > self.max_order_idr:
            raise PermissionError(f"order {quote_idr:,} IDR exceeds hard cap {self.max_order_idr:,}")
        return self._send("POST", "/api/v2/order", {"symbol": sym, "side": "BUY", "type": "MARKET",
                                                    "quoteOrderQty": int(quote_idr), "newClientOrderId": cid}, cid)

    def sell_market(self, symbol: str, quantity: Decimal, client_order_id: str, ref_price_idr: float) -> dict:
        """MARKET SELL of `quantity` base units. `ref_price_idr` is used only for the notional cap check."""
        sym, cid = self._check_symbol(symbol), self._check_cid(client_order_id)
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        # a SELL reduces exposure, so the cap is deliberately loose (x4): never trap ourselves in a position
        if float(quantity) * ref_price_idr > self.max_order_idr * 4:
            raise PermissionError("sell notional far above the configured cap; refusing as a likely units bug")
        return self._send("POST", "/api/v2/order", {"symbol": sym, "side": "SELL", "type": "MARKET",
                                                    "quantity": fmt(quantity), "newClientOrderId": cid}, cid)

    def limit_order(self, symbol: str, side: str, price: Decimal, quantity: Decimal, client_order_id: str,
                    time_in_force: str = "GTC") -> dict:
        sym, cid = self._check_symbol(symbol), self._check_cid(client_order_id)
        if side not in ("BUY", "SELL"):
            raise ValueError("side must be BUY or SELL")
        if float(price * quantity) > self.max_order_idr * (1 if side == "BUY" else 4):
            raise PermissionError("limit order notional exceeds the cap")
        return self._send("POST", "/api/v2/order", {"symbol": sym, "side": side, "type": "LIMIT", "price": fmt(price),
                                                    "quantity": fmt(quantity), "timeInForce": time_in_force,
                                                    "newClientOrderId": cid}, cid)

    def cancel(self, symbol: str, client_order_id: str | None = None, order_id: str | int | None = None) -> dict:
        sym = self._check_symbol(symbol)
        if order_id is not None:
            return self._send("DELETE", "/api/v2/order", {"symbol": sym, "orderId": order_id}, str(order_id))
        if client_order_id:
            cid = self._check_cid(client_order_id)
            return self._send("DELETE", "/api/v2/order", {"symbol": sym, "origClientOrderId": cid}, cid)
        raise ValueError("order_id or client_order_id required")
