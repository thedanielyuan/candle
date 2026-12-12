"""Public ETF and Bitcoin transaction snapshots, with no inferred publication history.

The ETF date marks a US session. Block time comes from a miner's block header.
Neither is a substitute for recording when the application first saw the data.
"""

from __future__ import annotations

import json
import logging
import math
import re
from datetime import UTC, date, datetime, timedelta

import httpx

log = logging.getLogger(__name__)
_ETF = "https://www.tftc.io/bitcoin-etf-flows"
_TRACKER = "The Commoner Bitcoin ETF Tracker by TFTC"
_EXPLORER = "https://mempool.space"
_SATS = 100_000_000
_LARGE_BTC = 100
_HASH = re.compile(r"[0-9a-f]{64}")
_INVALID = (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, OverflowError, OSError, RecursionError)


def _json(client: httpx.Client, url: str, limit: int = 64_000):
    """One bounded request, without retries or redirects to other hosts."""
    with client.stream("GET", url, timeout=httpx.Timeout(4, connect=2), follow_redirects=False) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_bytes():
            if len(data) + len(chunk) > limit:
                raise ValueError("oversized response")
            data.extend(chunk)
    return json.loads(data)


def _utc(now: datetime) -> datetime:
    return now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)


def _unavailable(source: str, url: str, note: str) -> dict:
    return {
        "status": "unavailable", "source": source, "url": url, "as_of": None,
        "display": "Unavailable", "note": note, "values": {},
    }


def _usd(row: dict) -> float:
    value = row["netFlowUsd"]
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("invalid net flow")
    return float(value)


def _five_sessions(rows: list, latest: dict) -> float | None:
    """Omit the aggregate if the auxiliary series is incomplete or inconsistent."""
    if not isinstance(rows, list) or len(rows) != 5:
        return None
    try:
        dates = [date.fromisoformat(r["date"]) for r in rows]
        if dates != sorted(set(dates), reverse=True) or rows[0]["date"] != latest["date"]:
            return None
        if _usd(rows[0]) != _usd(latest):
            return None
        return math.fsum(_usd(r) for r in rows)
    except (ValueError, KeyError, TypeError, OverflowError):
        return None


def collect_etf_flows(client: httpx.Client, now: datetime) -> dict:
    """Net creations less redemptions in USD across US spot Bitcoin ETFs."""
    now = _utc(now)
    try:
        payload = _json(client, f"{_ETF}/latest.json")
        latest = payload["latestSession"]
        session = date.fromisoformat(latest["date"])
        stamp = datetime.fromisoformat(payload["dateModified"])
        # TFTC stamps the session at 22:00 UTC. The release can be hours later.
        if (payload["units"] != "USD" or latest["date"] != payload["updatedThrough"]
                or stamp.tzinfo is None or stamp.astimezone(UTC).date() != session or stamp > now):
            raise ValueError("unexpected ETF date or units")
        net = _usd(latest)
        if net == 0 and not latest.get("perEtfUsd"):
            raise ValueError("holiday without fund reports")
        values = {"net_flow_usd": net}
        five = _five_sessions(payload.get("recentSessions", []), latest)
        if five is not None:
            values["net_flow_5_sessions_usd"] = five
    except _INVALID as exc:
        log.debug("US ETF figures unavailable: %s", exc)
        return _unavailable(_TRACKER, _ETF, "No valid US spot Bitcoin ETF session was available.")

    display = "No net flow"
    if net:
        amount = f"${abs(net) / 1e6:,.1f}M" if abs(net) >= 1e6 else f"${abs(net):,.0f}"
        display = f"{amount} {'inflow' if net > 0 else 'outflow'}"
    return {
        "status": "stale" if now - stamp > timedelta(days=4) else "ok",
        "source": _TRACKER, "url": _ETF, "as_of": stamp.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "display": display,
        "note": f"US spot ETFs on {session.isoformat()}. Figures can be revised. Data provided by SoSoValue.",
        "values": values,
    }


def _block(blocks: list, now: datetime) -> tuple[dict, datetime]:
    """Newest listed non-empty block with a header timestamp no later than now."""
    if not isinstance(blocks, list):
        raise ValueError("invalid block list")
    for block in blocks:
        if (not _HASH.fullmatch(block["id"]) or type(block["height"]) is not int or block["height"] <= 0
                or type(block["timestamp"]) is not int or block["timestamp"] <= 0
                or type(block["tx_count"]) is not int or block["tx_count"] < 1):
            raise ValueError("invalid block metadata")
        stamp = datetime.fromtimestamp(block["timestamp"], UTC)
        if stamp <= now and block["tx_count"] > 1:
            return block, stamp
    raise ValueError("no eligible block")


def _large_outputs(rows: list, count: int) -> list[int]:
    """Require a full, unduplicated block. Summary 'value' sums every output in satoshis."""
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("incomplete block")
    seen = set()
    large = []
    for i, row in enumerate(rows):
        txid, value = row["txid"], row["value"]
        if not _HASH.fullmatch(txid) or txid in seen:
            raise ValueError("invalid or duplicate transaction")
        seen.add(txid)
        if type(value) is not int or not 0 <= value <= 21_000_000 * _SATS:
            raise ValueError("invalid output amount")
        # The first row is the coinbase transaction (miner reward).
        if i and value >= _LARGE_BTC * _SATS:
            large.append(value)
    return large


def collect_large_transfers(client: httpx.Client, now: datetime) -> dict:
    """Proxy for large transaction activity, sampled from one confirmed block."""
    now = _utc(now)
    try:
        block, stamp = _block(_json(client, f"{_EXPLORER}/api/blocks"), now)
        block_id = block["id"]
        rows = _json(client, f"{_EXPLORER}/api/v1/block/{block_id}/summary", limit=4_000_000)
        large = _large_outputs(rows, block["tx_count"])
    except _INVALID as exc:
        log.debug("Large transaction data unavailable: %s", exc)
        return _unavailable("mempool.space", f"{_EXPLORER}/blocks", "No complete Bitcoin block was available.")

    count = len(rows) - 1
    return {
        "status": "stale" if now - stamp > timedelta(hours=2) else "ok",
        "source": "mempool.space", "url": f"{_EXPLORER}/block/{block_id}",
        "as_of": stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "display": f"{len(large):,} of {count:,} at ≥{_LARGE_BTC} BTC",
        "note": (
            f"One block (#{block['height']:,}), excluding the miner reward. Gross outputs can include change "
            "or internal transfers. This proxy cannot identify owners or trades."
        ),
        "values": {
            "block_height": block["height"], "threshold_btc": _LARGE_BTC, "tx_count": count,
            "large_tx_count": len(large), "large_tx_share": len(large) / count,
            "large_outputs_btc": sum(large) / _SATS,
        },
    }


def collect_flows(client: httpx.Client, now: datetime) -> dict[str, dict]:
    """Fetch independent public snapshots. Either source can be unavailable."""
    return {
        "etf_flows": collect_etf_flows(client, now),
        "large_transfers": collect_large_transfers(client, now),
    }
