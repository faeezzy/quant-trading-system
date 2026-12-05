"""Write-client tests — fake session, fake credentials, zero network."""
from decimal import Decimal

import pytest
import requests

from quant.data.collectors.indodax_private import sign
from quant.data.collectors.indodax_trade import (
    AmbiguousOrderError,
    IndodaxTradeClient,
    OrderRejected,
    fmt,
    quantize_down,
)


class Resp:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, ""

    def json(self):
        return self._body


class Session:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def _next(self):
        r = self.script.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def post(self, url, data=None, headers=None, timeout=None):
        self.calls.append(("POST", url, data, headers))
        return self._next()

    def delete(self, url, headers=None, timeout=None):
        self.calls.append(("DELETE", url, None, headers))
        return self._next()


def mk(script, **kw):
    s = Session(script)
    c = IndodaxTradeClient("KEYXXXX1234", "SECRET", session=s, sleep=lambda _: None, clock=lambda: 1_000.0,
                           min_interval=0, **kw)
    return c, s


OK = {"symbol": "BTCIDR", "orderId": 1, "clientOrderId": "c1", "side": "BUY", "type": "MARKET"}


def test_post_is_form_encoded_and_signed_over_the_body():
    c, s = mk([Resp(200, OK)])
    c.buy_market_quote("btcidr", 20_000, "c1")
    method, url, body, headers = s.calls[0]
    assert method == "POST" and url == "https://api.indodax.com/api/v2/order"
    assert "symbol=BTCIDR" in body and "side=BUY" in body and "type=MARKET" in body
    assert "quoteOrderQty=20000" in body and "newClientOrderId=c1" in body
    assert "timestamp=1000000" in body and "recvWindow=5000" in body
    assert headers["Sign"] == sign("SECRET", body) and headers["X-APIKEY"] == "KEYXXXX1234"
    assert headers["Content-Type"] == "application/x-www-form-urlencoded"


def test_sell_market_sends_quantity_not_quote():
    c, s = mk([Resp(200, OK)])
    c.sell_market("ETHIDR", Decimal("0.00123400"), "c2", ref_price_idr=30_000_000)
    body = s.calls[0][2]
    assert "side=SELL" in body and "quantity=0.001234" in body and "quoteOrderQty" not in body


def test_cancel_uses_delete_with_query_string():
    c, s = mk([Resp(200, OK)])
    c.cancel("BTCIDR", client_order_id="c1")
    method, url, body, headers = s.calls[0]
    assert method == "DELETE" and body is None and "origClientOrderId=c1" in url
    assert headers["Sign"] == sign("SECRET", url.split("?", 1)[1])


def test_hard_caps_and_input_validation():
    c, s = mk([], max_order_idr=50_000)
    with pytest.raises(PermissionError):
        c.buy_market_quote("BTCIDR", 50_001, "c1")
    with pytest.raises(PermissionError):
        c.buy_market_quote("DOGEIDR", 20_000, "c1")                 # symbol not allowed
    with pytest.raises(ValueError):
        c.buy_market_quote("BTCIDR", 20_000.5, "c1")                # IDR must be whole
    with pytest.raises(ValueError):
        c.buy_market_quote("BTCIDR", 20_000, "bad id!")             # client id charset
    with pytest.raises(ValueError):
        c.buy_market_quote("BTCIDR", 20_000, "x" * 37)              # too long
    with pytest.raises(PermissionError):
        c.sell_market("BTCIDR", Decimal(1), "c3", ref_price_idr=1_000_000_000)   # absurd notional -> units bug
    assert s.calls == []                                            # nothing ever left the machine


def test_allowlist_blocks_withdrawals():
    c, s = mk([])
    with pytest.raises(PermissionError):
        c._send("POST", "/api/v2/capital/withdraw/apply", {}, "x")
    with pytest.raises(PermissionError):
        c._send("DELETE", "/api/v2/fiat/withdraw", {}, "x")
    assert s.calls == []


@pytest.mark.parametrize("failure", [requests.Timeout(), requests.ConnectionError(), Resp(502, {}), Resp(500, {}),
                                     Resp(429, {})])
def test_post_failure_is_ambiguous_and_never_retried(failure):
    c, s = mk([failure, Resp(200, OK)])
    with pytest.raises(AmbiguousOrderError) as e:
        c.buy_market_quote("BTCIDR", 20_000, "c1")
    assert e.value.client_order_id == "c1" and len(s.calls) == 1     # exactly ONE attempt


def test_definitive_rejection_maps_to_order_rejected():
    c, _ = mk([Resp(400, {"code": -2010, "msg": "Order was rejected. duplicate client order id"})])
    with pytest.raises(OrderRejected) as e:
        c.buy_market_quote("BTCIDR", 20_000, "c1")
    assert e.value.code == -2010


def test_repr_hides_secret():
    c, _ = mk([])
    assert "SECRET" not in repr(c) and "KEYXXXX1234" not in repr(c)


def test_no_withdraw_style_methods_exist():
    public = [m for m in dir(IndodaxTradeClient) if not m.startswith("_")]
    assert not any(w in m.lower() for m in public for w in ("withdraw", "transfer", "fiat"))


def test_quantize_and_format():
    assert quantize_down("0.123456789", "0.00000001") == Decimal("0.12345678")      # always down
    assert quantize_down(5.99, "1") == Decimal(5)
    assert fmt(Decimal("0.00123400")) == "0.001234" and fmt(Decimal("1E-8")) == "0.00000001" and fmt(Decimal(100)) == "100"
