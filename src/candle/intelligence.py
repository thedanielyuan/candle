"""Point-in-time market context. No signal from this module enters a published forecast.

The cache holds the latest display values. The research log contains only numbers
we actually observed, timestamped *after* the requests completed. A stale or
unavailable reading is not a zero, and cannot be joined to a prediction.
"""

from __future__ import annotations

import json
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .config import Settings
from .data.http import USER_AGENT
from .news import FEEDS
from .data.store import _atomic_write
from . import events, flows, market_depth

log = logging.getLogger(__name__)

# Label, numerical feature for the paired experiment, maximum age in minutes.
# Fast readings describe a sample, never a continuous view of the market.
SIGNALS = {
    "order_book": ("Spot order book", "imbalance", 15),
    "open_interest": ("Open interest", "open_interest_btc", 15),
    "liquidations": ("Liquidation trades", "liquidation_share", 15),
    "large_transfers": ("Large transactions", "large_tx_share", 120),
    "etf_flows": ("US spot ETF flows", "net_flow_usd", 4 * 1440),
    "news_sentiment": ("Headline tone", "score", 360),
    "economic_calendar": ("US economic calendar", "within_24h", 1440),
}
# Minimum time between successful checks, in minutes. Don't download the same
# official calendar, daily fund data or large block on every headline refresh.
_RECHECK = {"large_transfers": 55, "etf_flows": 240, "economic_calendar": 360}
_HOSTS = {
    "api.coinbase.com", "www.okx.com", "www.deribit.com", "mempool.space", "www.tftc.io",
    "www.bls.gov", "www.federalreserve.gov",
}
_FORMAT = 1


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _time(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        raise ValueError("missing timezone")
    return value.astimezone(UTC)


_NEWS_HOSTS = {urlsplit(url).netloc for url in FEEDS.values()}


def _link(url: str, *, story: bool = False) -> str:
    if not isinstance(url, str) or not url or "\\" in url or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    hosts = _NEWS_HOSTS if story else _HOSTS
    return url if parts.scheme == "https" and parts.netloc in hosts else ""


def _missing(key: str) -> dict:
    return {"label": SIGNALS[key][0], "status": "unavailable", "display": "Unavailable",
            "as_of": None, "checked_at": None, "expires_at": None, "url": "", "source": "",
            "note": "No usable reading. The forecast can still run.", "values": {}}


def valid_feature(key: str, value: Any) -> bool:
    """Apply the same units and bounds to today's feed and historical replays."""
    if type(value) not in (int, float) or not math.isfinite(value):
        return False
    if key in ("order_book", "news_sentiment"):
        return -1 <= value <= 1
    if key in ("liquidations", "large_transfers"):
        return 0 <= value <= 1
    if key == "open_interest":
        return value > 0
    if key == "economic_calendar":
        return value >= 0
    return key == "etf_flows"  # Dollar flows can be positive, negative or zero.


def _validated(key: str, item: dict, now: datetime) -> dict:
    """Validate both fresh responses and cached data before showing or storing it."""
    label, feature, lifetime = SIGNALS[key]
    if not isinstance(item, dict) or item.get("status") not in ("ok", "stale", "unavailable"):
        return _missing(key)
    result = _missing(key)
    for name in ("source", "display", "note"):
        if isinstance(item.get(name), str) and item[name].strip():
            result[name] = item[name][:600]
    result["url"] = _link(item.get("url", ""))
    if item["status"] == "unavailable":
        result["display"] = "Unavailable"
        return result
    as_of = _time(item["as_of"])
    checked = _time(item["checked_at"]) if "checked_at" in item else now
    if as_of > checked or checked > now:
        return _missing(key)
    expires = as_of + timedelta(minutes=lifetime)
    values = item["values"]
    if not isinstance(values, dict) or not valid_feature(key, values.get(feature)) or not all(
        type(x) in (int, float) and math.isfinite(x) for x in values.values()
    ):
        return _missing(key)
    result.update(label=label, values=values, as_of=_iso(as_of), checked_at=_iso(checked),
                  expires_at=_iso(expires), status="stale" if now >= expires else item["status"])
    if key == "economic_calendar":
        result["events"] = [
            {"time": _iso(_time(row["time"])), "label": str(row["label"])[:130], "url": _link(row["url"])}
            for row in item["events"] if _time(row["time"]) > now and _link(row["url"])
        ]
        result = events.upcoming(result, now)
    if key == "news_sentiment":
        result["stories"] = [
            {"label": row["label"], "url": row["url"], "score": row["score"]}
            for row in item.get("stories", []) if row["label"] in ("Positive", "Neutral", "Negative")
            and _link(row["url"], story=True) and row["score"] in (-1, 0, 1)
        ]
    return result


def _safe(key: str, raw: dict, now: datetime) -> dict:
    try:
        return _validated(key, raw, now)
    except (ValueError, AttributeError, KeyError, TypeError, OverflowError, IndexError) as exc:
        log.info("Discarding invalid %s snapshot: %s", key, exc)
        return _missing(key)


def _cache(path: Path, now: datetime) -> dict | None:
    try:
        saved = json.loads(path.read_bytes())
        if saved["format"] != _FORMAT or _time(saved["observed_at"]) > now:
            return None
        signals = {}
        for key in SIGNALS:
            raw = saved["signals"].get(key)
            item = _safe(key, raw, now)
            if item["status"] != "unavailable" and (
                not raw.get("checked_at") or _time(item["checked_at"]) > _time(saved["observed_at"])
            ):
                item = _missing(key)
            signals[key] = item
        return {"format": _FORMAT, "observed_at": saved["observed_at"], "signals": signals}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        return None


def _fetch(client: httpx.Client, now: datetime, news: dict, previous: dict) -> dict:
    jobs = {
        "order_book": market_depth.order_book,
        "open_interest": market_depth.open_interest,
        "liquidations": market_depth.liquidations,
        "large_transfers": flows.collect_large_transfers,
        "etf_flows": flows.collect_etf_flows,
        "economic_calendar": events.economic_calendar,
        "news_sentiment": lambda _, when: events.news_sentiment(news, when),
    }

    def collect(key: str) -> dict:
        last = previous.get(key)
        if last and last["status"] == "ok" and key in _RECHECK:
            if now - _time(last["checked_at"]) < timedelta(minutes=_RECHECK[key]):
                return last
        try:
            return jobs[key](client, now)
        except Exception as exc:
            # Isolate provider format changes and outages from the other feeds.
            log.warning("Could not refresh %s: %s", key, exc)
            return _missing(key)

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        return dict(zip(jobs, pool.map(collect, jobs), strict=True))


def _archive(path: Path, snapshot: dict) -> None:
    """One append per actual online check. No titles, URLs or backfilled history."""
    readings = {
        key: {name: item[name] for name in ("as_of", "expires_at", "checked_at", "values")}
        for key, item in snapshot["signals"].items() if item["status"] == "ok"
        and (key != "economic_calendar" or item["values"].get("complete") == 1)
    }
    row = {"format": _FORMAT, "observed_at": snapshot["observed_at"], "signals": readings}
    line = json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file:
        if os.name == "posix":
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX)
        if file.seek(0, os.SEEK_END):
            file.seek(-1, os.SEEK_END)
            if file.read(1) != b"\n":
                file.write(b"\n")
        file.write(line)
        file.flush()
        os.fsync(file.fileno())


def get_intelligence(
    settings: Settings, *, news: dict | None = None, refresh: bool = False, now: datetime | None = None,
) -> dict[str, Any] | None:
    """Read without network or disk writes unless explicitly refreshing the snapshot."""
    start = now.astimezone(UTC) if now is not None else datetime.now(UTC)
    path = settings.raw_dir / "intelligence.json"
    cached = _cache(path, start)
    if not refresh:
        return cached
    previous = (cached or {}).get("signals", {})
    try:
        with httpx.Client(timeout=httpx.Timeout(6, connect=3), headers={"User-Agent": USER_AGENT}) as client:
            responses = _fetch(client, start, news or {}, previous)
    except (OSError, httpx.HTTPError, RuntimeError, ValueError) as exc:
        log.warning("Market context unavailable: %s", exc)
        responses = {}
    # A supplied clock is for deterministic replay in tests. Production always
    # stamps receipt after the last response, independently of the forecast clock.
    seen = start if now is not None else datetime.now(UTC)
    signals = {}
    for key in SIGNALS:
        item = _safe(key, responses.get(key), seen)
        last = previous.get(key)
        if item["status"] == "unavailable" and last and last["status"] != "unavailable":
            item = {**_safe(key, last, seen), "status": "stale"}
        signals[key] = item
    snapshot = {"format": _FORMAT, "observed_at": _iso(seen), "signals": signals}
    try:
        _archive(settings.artifacts_dir / "intelligence.jsonl", snapshot)
    except OSError as exc:
        log.warning("Market observations could not be archived: %s", exc)
    try:
        payload = json.dumps(snapshot, indent=2, allow_nan=False) + "\n"
        _atomic_write(path, lambda tmp: tmp.write_text(payload, encoding="utf-8"))
    except OSError as exc:
        log.warning("Could not cache market observations: %s", exc)
    return snapshot
