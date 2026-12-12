"""Offline contract checks for market observations. No requests leave MockTransport."""

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from candle.market_depth import liquidations, open_interest, order_book

NOW = datetime(2026, 12, 11, 22, 0, tzinfo=UTC)
MS = int(NOW.timestamp() * 1000)


def _book():
    return {"pricebook": {
        "product_id": "BTC-USD",
        "time": "2026-12-11T21:59:59.100000Z",
        "bids": [{"price": str(49999 - i), "size": "0.03"} for i in range(20)],
        "asks": [{"price": str(50001 + i), "size": "0.01"} for i in range(20)],
    }}


def _interest():
    return {"code": "0", "data": [{
        "instId": "BTC-USDT-SWAP", "instType": "SWAP", "ts": str(MS),
        "oi": "3000000", "oiCcy": "30000", "oiUsd": "1500000000",
    }]}


def _trades(flags=("M", "T", "MT", None)):
    trades = []
    for i, flag in enumerate(flags):
        trade = {
            "instrument_name": "BTC-PERPETUAL", "trade_id": str(i),
            "timestamp": MS - i * 10000, "amount": 100 * (i + 1),
        }
        if flag:
            trade["liquidation"] = flag
        trades.append(trade)
    return {"jsonrpc": "2.0", "result": {"trades": trades, "has_more": True}}


def _get(fn, payload, now=NOW):
    requests = []

    def handle(req):
        requests.append(req)
        return httpx.Response(200, content=json.dumps(payload))

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        result = fn(client, now)
    assert len(requests) == 1 and requests[0].method == "GET"
    assert str(requests[0].url) == result["url"]
    assert result["url"].startswith("https://")
    assert max(requests[0].extensions["timeout"].values()) <= 3
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    return result


def _unavailable(result):
    assert result["status"] == "unavailable" and result["display"] == "Unavailable"
    assert result["as_of"] is None and result["values"] == {}
    assert result["note"]


def test_book_imbalance_is_signed_btc_fraction_and_spread_uses_mid():
    item = _get(order_book, _book())
    assert item["status"] == "ok" and item["as_of"] == "2026-12-11T21:59:59Z"
    assert item["source"] == "Coinbase" and "product_id=BTC-USD&limit=20" in item["url"]
    assert item["values"] == pytest.approx({
        "imbalance": 0.5, "bid_btc": 0.6, "ask_btc": 0.2, "levels": 20, "spread_bps": 0.4,
    })
    assert "+50.0%" in item["display"]


@pytest.mark.parametrize("defect", ("instrument", "empty", "short", "crossed", "duplicate", "size", "naive"))
def test_book_rejects_ambiguous_depth_and_timestamps(defect):
    doc = _book()
    book = doc["pricebook"]
    if defect == "instrument":
        book["product_id"] = "ETH-USD"
    elif defect == "empty":
        book["bids"] = []
    elif defect == "short":
        book["asks"].pop()
    elif defect == "crossed":
        book["asks"][0]["price"] = "49000"
    elif defect == "duplicate":
        book["bids"][1] = book["bids"][0]
    elif defect == "size":
        book["asks"][1]["size"] = "NaN"
    else:
        book["time"] = "2026-12-11T21:59:59"
    _unavailable(_get(order_book, doc))


def test_open_interest_uses_coin_and_usd_fields_not_contract_count():
    result = _get(open_interest, _interest())
    assert result["source"] == "OKX" and "instId=BTC-USDT-SWAP" in result["url"]
    assert result["values"] == {"open_interest_btc": 30_000, "open_interest_usd": 1_500_000_000}
    assert result["as_of"] == "2026-12-11T22:00:00Z"
    for field, bad in (
        ("instId", "BTC-USD-SWAP"), ("instType", "FUTURES"), ("oiUsd", "NaN"), ("oiCcy", False),
        ("oiCcy", "-100"), ("ts", MS / 1000), ("ts", MS + 60000),
    ):
        payload = _interest()
        payload["data"][0][field] = bad
        _unavailable(_get(open_interest, payload))


def test_liquidations_count_trades_once_and_show_observed_time_span():
    result = _get(liquidations, _trades())
    assert result["source"] == "Deribit" and "instrument_name=BTC-PERPETUAL" in result["url"]
    assert "count=1000" in result["url"] and "sorting=desc" in result["url"]
    assert result["status"] == "ok"
    assert result["values"] == {
        "liquidation_trades": 3, "liquidation_usd": 600, "liquidation_share": 0.6,
        "sample_trades": 4, "span_seconds": 30,
    }
    assert "3 of 4" in result["note"] and "30s" in result["note"]


def test_no_flags_differs_from_missing_unsupported_or_invalid_trades():
    sample = _get(liquidations, _trades((None, None)))
    assert sample["status"] == "ok" and sample["values"]["liquidation_trades"] == 0
    assert sample["display"] == "No flags in sample"
    _unavailable(_get(liquidations, {"jsonrpc": "2.0", "error": {"code": 123}}))
    _unavailable(_get(liquidations, _trades(())))
    for field, bad in (
        ("instrument_name", "ETH-PERPETUAL"), ("trade_id", "1"),
        ("liquidation", "unknown"), ("liquidation", None),
        ("amount", 0), ("amount", "Infinity"), ("timestamp", "yesterday"),
    ):
        payload = _trades()
        payload["result"]["trades"][0][field] = bad
        _unavailable(_get(liquidations, payload))


@pytest.mark.parametrize("fn,data,minutes", ((order_book, _book, 2), (open_interest, _interest, 5),
                                           (liquidations, _trades, 5)))
def test_stale_data_retains_exchange_time_and_values(fn, data, minutes):
    fresh = _get(fn, data())
    delayed = _get(fn, data(), NOW + timedelta(minutes=minutes, seconds=1))
    assert delayed == {**fresh, "status": "stale"}


@pytest.mark.parametrize("failure", ("timeout", "html", "redirect", "oversize", "throttle"))
def test_network_errors_never_turn_into_zero_liquidations(failure):
    def handle(request):
        assert request.url.host == "www.deribit.com"
        if failure == "timeout":
            raise httpx.ReadTimeout("timeout")
        if failure == "redirect":
            return httpx.Response(302, headers={"Location": "https://example.com/other"})
        if failure == "oversize":
            return httpx.Response(200, content=b" " * (1024 * 1024) + json.dumps(_trades()).encode())
        if failure == "throttle":
            return httpx.Response(429)
        return httpx.Response(200, text="<html>Unavailable</html>")

    with httpx.Client(transport=httpx.MockTransport(handle), follow_redirects=True) as client:
        _unavailable(liquidations(client, NOW))
