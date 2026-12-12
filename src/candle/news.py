"""Bitcoin headlines for display only. No articles or feed data enter the model."""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from xml.etree import ElementTree

import httpx

from .config import Settings, get_settings
from .data.http import USER_AGENT
from .data.store import _atomic_write

log = logging.getLogger("candle.news")
FEEDS = {
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "Cointelegraph": "https://cointelegraph.com/rss/tag/bitcoin",
    "Decrypt": "https://decrypt.co/feed",
    "Bitcoin Magazine": "https://bitcoinmagazine.com/feed",
}
_BITCOIN = re.compile(r"\b(?:btc|bitcoins?(?!\s+(?:cash|sv|gold)\b))\b", re.I)
_MAX_BYTES = 512 * 1024
_MAX_AGE = timedelta(days=7)
_MAX_ITEMS = 12


def _iso(stamp: datetime) -> str:
    return stamp.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _story(source: str, title: str, url: str, published: datetime, now: datetime) -> dict[str, str] | None:
    """Apply the same allowlist and age checks to RSS input and disk cache."""
    if not isinstance(title, str) or not isinstance(url, str) or source not in FEEDS:
        return None
    if published.tzinfo is None or not now - _MAX_AGE <= published <= now:
        return None
    title = " ".join(re.sub(r"<[^>]*>", "", unescape(title)).split())
    title = "".join(c for c in title if c.isprintable())
    if len(title) > 300 or not _BITCOIN.search(title):
        return None
    if len(url) > 2048 or re.search(r"""[\s\x00-\x1f\x7f<>"'\\]""", url):
        return None
    link = urlsplit(url)
    if link.scheme != "https" or link.netloc != urlsplit(FEEDS[source]).netloc or not link.path.strip("/"):
        return None
    # These publishers use path-based article URLs. Discard tracking parameters.
    return {"title": title, "url": f"https://{link.netloc}{link.path}", "source": source, "published_at": _iso(published)}


def _fetch(client: httpx.Client, source: str, now: datetime) -> list[dict[str, str]] | None:
    try:
        # No redirects or requests to URLs supplied by the feed.
        with client.stream("GET", FEEDS[source]) as response:
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > _MAX_BYTES:
                    raise ValueError("feed too large")
        xml = body.decode("utf-8")
        if "<!DOCTYPE" in xml or "\x00" in xml:
            raise ValueError("unexpected XML declaration")
        items = ElementTree.fromstring(xml).findall("./channel/item")
        if not items:
            raise ValueError("no RSS items")
        stories = []
        for item in items:
            try:
                published = parsedate_to_datetime(item.findtext("pubDate", "").strip())
                story = _story(source, item.findtext("title", ""), item.findtext("link", "").strip(), published, now)
                if story:
                    stories.append(story)
            except (ValueError, TypeError, OverflowError):
                continue  # One bad date or URL must not remove a publisher's other articles.
        return stories
    except (httpx.HTTPError, OSError, ValueError, ElementTree.ParseError) as exc:
        log.info("%s feed unavailable: %s", source, exc)
        return None


def _latest(stories: list[dict[str, str]]) -> list[dict[str, str]]:
    by_url, by_title = set(), set()
    result = []
    for story in sorted(stories, key=lambda item: item["published_at"], reverse=True):
        url = story["url"].rstrip("/")
        title = re.sub(r"\W", "", story["title"].casefold())
        if url in by_url or title in by_title:
            continue
        by_url.add(url)
        by_title.add(title)
        result.append(story)
        if len(result) == _MAX_ITEMS:
            break
    return result


def _cached(path: Path, now: datetime) -> tuple[list[dict[str, str]], datetime | None, list[str]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        fetched = datetime.fromisoformat(data["fetched_at"])
        if fetched.tzinfo is None or fetched > now:
            raise ValueError("bad fetch time")
        stories = []
        for row in data["items"]:
            story = _story(row["source"], row["title"], row["url"], datetime.fromisoformat(row["published_at"]), now)
            if story:
                stories.append(story)
        return stories, fetched, [source for source in FEEDS if source in data.get("failed_sources", [])]
    except (OSError, ValueError, TypeError, OverflowError, KeyError, RecursionError):
        return [], None, []


def get_news(
    settings: Settings | None = None, *, refresh: bool = False, now: datetime | None = None,
) -> dict[str, Any]:
    """Read the local snapshot, optionally refreshing all four feeds concurrently.

    Failed refreshes keep the previous fetch time and never replace the last good
    snapshot with an empty feed. All returned timestamps are ISO 8601 UTC strings.
    """
    now = datetime.now(UTC) if now is None else now.astimezone(UTC)
    path = (settings or get_settings()).raw_dir / "news.json"
    stories, fetched, failed = _cached(path, now)
    updated = False
    if refresh:
        headers = {"User-Agent": USER_AGENT, "Accept": "application/rss+xml, application/xml, text/xml"}
        try:
            with httpx.Client(timeout=httpx.Timeout(5, connect=3), headers=headers) as client:
                with ThreadPoolExecutor(max_workers=len(FEEDS)) as pool:
                    results = list(pool.map(lambda source: _fetch(client, source, now), FEEDS))
            failed = [source for source, batch in zip(FEEDS, results) if batch is None]
            fresh = [story for batch in results if batch for story in batch]
            if fresh:
                stories = fresh + [story for story in stories if story["source"] in failed]
                fetched, updated = now, True
        except (OSError, httpx.HTTPError, ValueError) as exc:
            log.info("news refresh failed: %s", exc)
            failed = list(FEEDS)
    items = _latest(stories)
    stale = (
        not items or fetched is None or (refresh and not updated)
        or now - fetched >= timedelta(hours=6)
        or now - datetime.fromisoformat(items[0]["published_at"]) >= timedelta(days=1)
    )
    snapshot = {"items": items, "fetched_at": _iso(fetched) if fetched else None, "stale": stale, "failed_sources": failed}
    if updated:
        try:
            _atomic_write(path, lambda tmp: tmp.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8"))
        except OSError as exc:
            log.warning("unable to cache headlines: %s", exc)
    return snapshot
