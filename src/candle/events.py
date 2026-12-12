"""Descriptive BTC headline tone and upcoming US economic events.

Use only the validated news feed for sentiment. The economic calendar requests
known official schedule pages and never follows URLs found in their contents.
Neither source provides evidence that Bitcoin will move in a given direction.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from html import unescape
from zoneinfo import ZoneInfo

import httpx

from .news import _iso, _latest, _story

log = logging.getLogger(__name__)

_POSITIVE = re.compile(
    r"\b(?:bullish|rall(?:y|ies|ied)|jump(?:s|ed)?|gain(?:s|ed)?|surge[sd]?|soar(?:s|ed)?|"
    r"rebound(?:s|ed)?|rise[sn]?|rose|recover(?:s|ed)?|climb(?:s|ed)?|inflows?|"
    r"record high|all[- ]time high|breakout|approval|approved)\b"
)
_NEGATIVE = re.compile(
    r"\b(?:bearish|drop(?:s|ped)?|fall(?:s|en)?|fell|crash(?:es|ed)?|plunge[sd]?|slide[sd]?|slid|"
    r"slump(?:s|ed)?|tumble[sd]?|sinks?|sank|sell[- ]off|outflows?|loss(?:es)?|"
    r"hack(?:s|ed)?|theft|fraud|flaw|rejected|lawsuit|ban(?:s|ned)?)\b"
)
_UNCERTAIN = re.compile(r"\b(?:not|no|never|without|might|may|could|would|if)\b|n['’]t\b|\?")
_CLAUSE = re.compile(r"[,;]|\b(?:as|while|after|before|amid|despite|but)\b")


def _tone(title: str) -> int:
    """One vote per headline. Ignore speculative or conflicting cues."""
    title = title.casefold()
    if _UNCERTAIN.search(title):
        return 0
    btc = " ".join(c for c in _CLAUSE.split(title) if re.search(r"\b(?:btc|bitcoins?)\b", c))
    return int(bool(_POSITIVE.search(btc))) - int(bool(_NEGATIVE.search(btc)))


def news_sentiment(news: dict, now: datetime) -> dict:
    """Classify recent titles locally without fetching articles or following links."""
    now = now.astimezone(UTC)
    result = {
        "status": "unavailable", "source": "Bitcoin headlines", "url": "", "as_of": None,
        "display": "No recent headlines", "note": "No eligible Bitcoin headlines in the last 24 hours.",
        "values": {}, "stories": [],
    }
    try:
        fetched = datetime.fromisoformat(news["fetched_at"])
        if fetched.tzinfo is None or fetched > now:
            return result
    except (KeyError, TypeError, ValueError):
        return result
    eligible = []
    for item in news.get("items") or []:
        try:
            published = datetime.fromisoformat(item["published_at"])
            row = _story(item["source"], item["title"], item["url"], published, fetched)
            if row and now - published < timedelta(days=1):
                eligible.append(row)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    stories = []
    for row in _latest(eligible):
        score = _tone(row["title"])
        stories.append({"url": row["url"], "label": ("Negative", "Neutral", "Positive")[score + 1], "score": score})
    if not stories:
        return result

    n = len(stories)
    pos = sum(s["score"] > 0 for s in stories)
    neg = sum(s["score"] < 0 for s in stories)
    neutral = n - pos - neg
    label = "Positive" if pos > neg else "Negative" if neg > pos else "Mixed" if pos else "Neutral"
    return {
        **result, "status": "stale" if news.get("stale") or now - fetched >= timedelta(hours=6) else "ok",
        "as_of": _iso(fetched), "display": f"{label} · {n} headline{'s' if n != 1 else ''}",
        "note": f"{pos} positive, {neg} negative, {neutral} neutral in 24h. Title keywords can miss context.",
        "values": {"positive": pos, "negative": neg, "neutral": neutral, "count": n, "score": (pos - neg) / n},
        "stories": stories,
    }


_BLS = "https://www.bls.gov/schedule/news_release/"
_FED = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
_SCHEDULES = {
    "US CPI": _BLS + "cpi.htm",
    "US jobs report": _BLS + "empsit.htm",
    "US PPI": _BLS + "ppi.htm",
    "FOMC statement": _FED,
}
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_EASTERN = ZoneInfo("America/New_York")
_LIMIT = 512 * 1024


def _plain(text: str) -> str:
    return " ".join(unescape(re.sub(r"<[^>]+>", "", text)).split())


def _bls_dates(html: str):
    # BLS table rows list reference month, release date, then Eastern release time.
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", html, re.I | re.S):
        cells = [_plain(c) for c in re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.I | re.S)]
        if len(cells) != 3:
            continue
        date = re.fullmatch(r"([a-zA-Z]+)\.? (\d{1,2}), (\d{4})", cells[1])
        time = re.fullmatch(r"(\d{1,2}):(\d{2}) (AM|PM)", cells[2], re.I)
        if not date or not time or not 1 <= int(time[1]) <= 12:
            continue
        try:
            month = _MONTHS.index(date[1][:3].lower()) + 1
            hour = int(time[1]) % 12 + (12 if time[3].upper() == "PM" else 0)
            yield datetime(int(date[3]), month, int(date[2]), hour, int(time[2]), tzinfo=_EASTERN)
        except ValueError:
            continue


def _fed_dates(html: str):
    # The Fed normally publishes a 2 pm ET statement on the second day.
    # Strategy-only meetings (e.g. October 2027) have no scheduled decision.
    years = re.split(r"\b(\d{4}) FOMC Meetings\b", html)
    for year, panel in zip(years[1::2], years[2::2]):
        for block in panel.split("fomc-meeting__month")[1:]:
            if "strategy meeting" in _plain(block).lower():
                continue
            month = _plain(block.partition(">")[2].partition("</div>")[0]).split("/")[-1]
            days = _plain(block.partition("fomc-meeting__date")[2].partition(">")[2].partition("</div>")[0])
            match = re.fullmatch(r"\d{1,2}\s*[-–]\s*(\d{1,2})\*?", days)
            if match:
                try:
                    m = _MONTHS.index(month[:3].lower()) + 1
                    yield datetime(int(year), m, int(match[1]), 14, tzinfo=_EASTERN)
                except ValueError:
                    continue


def _schedule(client: httpx.Client, label: str, now: datetime) -> list[dict]:
    url = _SCHEDULES[label]
    try:
        with client.stream(
            "GET", url, headers={"Accept": "text/html"}, follow_redirects=False, timeout=httpx.Timeout(4, connect=2)
        ) as response:
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_bytes():
                if len(body) + len(chunk) > _LIMIT:
                    raise ValueError("calendar too large")
                body.extend(chunk)
        html = body.decode("utf-8")
        dates = _fed_dates(html) if url == _FED else _bls_dates(html)
        times = sorted({_iso(stamp) for stamp in dates if stamp > now})
        return [{"label": label, "time": stamp, "url": url} for stamp in times]
    except (httpx.HTTPError, OSError, ValueError, OverflowError) as exc:
        log.info("%s schedule unavailable: %s", label, exc)
        return []


def upcoming(calendar: dict, now: datetime) -> dict:
    """Drop past events from a saved snapshot while keeping the original retrieval time."""
    now = now.astimezone(UTC)
    future = []
    for event in calendar.get("events") or []:
        try:
            stamp = datetime.fromisoformat(event["time"])
            label = event["label"]
            if stamp > now and event["url"] == _SCHEDULES[label]:
                future.append({"label": label, "time": _iso(stamp), "url": _SCHEDULES[label]})
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    future = sorted(future, key=lambda e: e["time"])[:8]
    if not future:
        return {
            **calendar, "status": "unavailable", "display": "No upcoming releases",
            "note": "No future releases verified. Check the official schedules.", "events": [], "values": {},
        }
    hours = [(datetime.fromisoformat(e["time"]) - now).total_seconds() / 3600 for e in future]
    values = {
        # Partial schedules can still be displayed. Missing releases must not
        # become zero-event examples in the research log.
        "complete": int(calendar.get("values", {}).get("complete") == 1),
        "count": len(hours), "within_24h": sum(h <= 24 for h in hours),
        "within_7d": sum(h <= 168 for h in hours), "hours_to_next": round(hours[0], 3),
    }
    return {**calendar, "display": future[0]["label"], "events": future, "values": values, "url": future[0]["url"]}


def economic_calendar(client: httpx.Client, now: datetime) -> dict:
    """Read up to eight upcoming economic releases, allowing partial coverage."""
    now = now.astimezone(UTC)
    with ThreadPoolExecutor(max_workers=len(_SCHEDULES)) as pool:
        batches = list(pool.map(lambda label: _schedule(client, label, now), _SCHEDULES))
    missing = [label for label, rows in zip(_SCHEDULES, batches) if not rows]
    entries = [event for batch in batches for event in batch]
    note = "Times may change. FOMC statements use the usual 2 pm Eastern slot."
    if missing:
        note += " Missing schedules include " + ", ".join(missing) + "."
    return upcoming({
        "status": "ok", "source": "US BLS and Federal Reserve", "url": "https://www.bls.gov/schedule/",
        "as_of": _iso(now) if entries else None, "note": note, "events": entries,
        "values": {"complete": int(not missing)},
    }, now)


def collect_events(client: httpx.Client, now: datetime, news: dict) -> dict[str, dict]:
    return {"news_sentiment": news_sentiment(news, now), "economic_calendar": economic_calendar(client, now)}

