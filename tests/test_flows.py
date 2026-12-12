"""Mock public ETF and full-block transaction feeds, without network access."""

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from candle.flows import collect_etf_flows, collect_flows, collect_large_transfers

NOW = datetime(2026, 12, 11, 8, 0, tzinfo=UTC)
ETF = "https://www.tftc.io/bitcoin-etf-flows/latest.json"
BLOCKS = "https://mempool.space/api/blocks"
BLOCK = "a" * 64
SUMMARY = f"https://mempool.space/api/v1/block/{BLOCK}/summary"
BTC = 100_000_000


def _etf():
    latest = {"date": "2026-12-10", "netFlowUsd": -1_200_000, "vendorNetFlowUsd": -1_000_000}
    return {
        "latestSession": latest.copy(), "dateModified": "2026-12-10T22:00:00Z",
        "units": "USD", "updatedThrough": latest["date"],
        "recentSessions": [
            latest, *({"date": f"2026-12-{n:02}", "netFlowUsd": 400_000} for n in (9, 8, 7, 4)),
        ],
    }


def _blocks():
    return [{"id": BLOCK, "height": 973210, "timestamp": int(NOW.timestamp()) - 120, "tx_count": 4}]


def _summary():
    # Large dummy coinbase exercises the explicit exclusion. Test both sides of the threshold.
    return [{"txid": f"{i:064x}", "value": value} for i, value in enumerate(
        (200 * BTC, 100 * BTC - 1, 100 * BTC, 101 * BTC + 1)
    )]


def _client(routes):
    def handler(request):
        assert request.method == "GET"
        assert max(request.extensions["timeout"].values()) <= 4
        reply = routes[str(request.url)]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json=reply)

    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def test_signed_etf_usd_and_gross_output_share_are_json_safe():
    with _client({ETF: _etf(), BLOCKS: _blocks(), SUMMARY: _summary()}) as client:
        result = collect_flows(client, NOW)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    etf, large = result["etf_flows"], result["large_transfers"]
    assert etf["status"] == large["status"] == "ok"
    assert etf["as_of"] == "2026-12-10T22:00:00Z" and "outflow" in etf["display"]
    assert "Data provided by SoSoValue" in etf["note"] and "TFTC" in etf["source"]
    assert etf["values"] == {"net_flow_usd": -1_200_000, "net_flow_5_sessions_usd": 400_000}
    assert large["as_of"] == "2026-12-11T07:58:00Z"
    assert large["url"] == f"https://mempool.space/block/{BLOCK}"
    assert "change" in large["note"] and "One block" in large["note"]
    assert large["values"] == {
        "block_height": 973210, "tx_count": 3, "large_tx_count": 2,
        "threshold_btc": 100, "large_tx_share": 2 / 3, "large_outputs_btc": 201.00000001,
    }


def test_stale_values_remain_dated_and_no_missing_etf_sessions_filled():
    etf = _etf()
    etf["recentSessions"][-1] = etf["recentSessions"][1]
    with _client({ETF: etf, BLOCKS: _blocks(), SUMMARY: _summary()}) as client:
        result = collect_flows(client, NOW + timedelta(days=5))
    assert all(r["status"] == "stale" for r in result.values())
    assert result["etf_flows"]["values"] == {"net_flow_usd": -1_200_000}
    assert result["large_transfers"]["as_of"] == "2026-12-11T07:58:00Z"


@pytest.mark.parametrize("bad", ["holiday", "missing", "future", "units", "mismatched_date", "nonfinite"])
def test_invalid_etf_values_are_unavailable_not_zero(bad):
    etf = _etf()
    if bad == "holiday":
        etf["latestSession"]["netFlowUsd"] = 0
    elif bad == "missing":
        etf["latestSession"]["netFlowUsd"] = None
    elif bad == "future":
        etf["dateModified"] = "2026-12-11T22:00:00Z"
        etf["updatedThrough"] = etf["latestSession"]["date"] = "2026-12-11"
    elif bad == "units":
        etf["units"] = "BTC"
    elif bad == "mismatched_date":
        etf["updatedThrough"] = "2026-12-09"
    elif bad == "nonfinite":
        etf["latestSession"]["netFlowUsd"] = float("inf")
        etf = httpx.Response(200, content=json.dumps(etf))
    with _client({ETF: etf}) as client:
        result = collect_etf_flows(client, NOW)
    assert result["status"] == "unavailable" and result["values"] == {} and result["as_of"] is None


def test_a_reported_zero_and_no_large_transactions_are_observations():
    etf = _etf()
    etf["latestSession"].update(netFlowUsd=0, perEtfUsd={"BTC": 0})
    summary = _summary()
    for tx in summary[1:]:
        tx["value"] = BTC
    with _client({ETF: etf, BLOCKS: _blocks(), SUMMARY: summary}) as client:
        result = collect_flows(client, NOW)
    assert result["etf_flows"]["values"] == {"net_flow_usd": 0}
    assert result["large_transfers"]["values"]["large_tx_share"] == 0


def test_skip_future_and_coinbase_only_blocks():
    blocks = _blocks()
    blocks[:0] = [
        {**blocks[0], "id": "b" * 64, "timestamp": int(NOW.timestamp()) + 1},
        {**blocks[0], "id": "c" * 64, "tx_count": 1},
    ]
    with _client({BLOCKS: blocks, SUMMARY: _summary()}) as client:
        assert collect_large_transfers(client, NOW)["values"]["large_tx_count"] == 2


@pytest.mark.parametrize("bad", ["partial", "duplicate", "hash", "negative", "units", "empty", "too_big"])
def test_no_partial_or_invalid_block_scores(bad):
    blocks, rows = _blocks(), _summary()
    if bad == "partial":
        rows.pop()
    elif bad == "duplicate":
        rows[1] = rows[0]
    elif bad == "hash":
        blocks[0]["id"] = "../other"
    elif bad == "negative":
        rows[2]["value"] = -1
    elif bad == "units":
        rows[2]["value"] = 10.2
    elif bad == "empty":
        blocks = []
    elif bad == "too_big":
        blocks = httpx.Response(200, content=json.dumps(blocks) + " " * 65_000)
    with _client({BLOCKS: blocks, SUMMARY: rows}) as client:
        result = collect_large_transfers(client, NOW)
    assert result["status"] == "unavailable" and result["values"] == {} and result["as_of"] is None


def test_failures_are_isolated_and_redirects_are_never_followed():
    with _client({ETF: httpx.ReadTimeout("test"), BLOCKS: _blocks(), SUMMARY: _summary()}) as client:
        result = collect_flows(client, NOW)
    assert result["etf_flows"]["status"] == "unavailable"
    assert result["large_transfers"]["status"] == "ok"
    redirect = httpx.Response(302, headers={"Location": "https://example.com/"})
    with _client({ETF: _etf(), BLOCKS: redirect}) as client:
        result = collect_flows(client, NOW)
    assert result["etf_flows"]["status"] == "ok"
    assert result["large_transfers"]["status"] == "unavailable"
