"""Headlines are untrusted input and optional, even on online forecast runs."""

import json
from datetime import UTC, datetime, timedelta
from xml.sax.saxutils import escape

import httpx
import pytest

from candle import news
from candle.config import Settings

NOW = datetime(2026, 12, 11, 18, 30, tzinfo=UTC)
URL = "https://www.coindesk.com/markets/story"


def item(title="Bitcoin update", url=URL, when="Fri, 11 Dec 2026 18:00:00 +0000"):
    return f"<item><title>{escape(title)}</title><link>{escape(url)}</link><pubDate>{when}</pubDate></item>"


def rss(*entries):
    return f"<rss><channel>{''.join(entries)}</channel></rss>"


@pytest.fixture
def feeds(tmp_path, monkeypatch):
    settings = Settings(home=tmp_path)
    bodies = {}
    original = httpx.Client

    def request(req):
        assert str(req.url) in news.FEEDS.values()
        assert req.extensions["timeout"]["read"] <= 5
        if req.url.host not in bodies:
            raise httpx.ConnectTimeout("unavailable")
        return httpx.Response(200, text=bodies[req.url.host])

    monkeypatch.setattr(news.httpx, "Client", lambda **kwargs: original(transport=httpx.MockTransport(request), **kwargs))
    return settings, bodies


def test_newest_first_deduplicates_normalizes_dates_and_strips_markup(feeds):
    settings, bodies = feeds
    bodies["www.coindesk.com"] = rss(
        item("<b>Bitcoin</b>   &amp; the Fed", URL + "?utm_source=rss#top"),
        item("Older Bitcoin headline", URL + "/", "Fri, 11 Dec 2026 17:50:00 +0000"),
        item("Bitcoin & the Fed!", URL + "/other", "Fri, 11 Dec 2026 17:40:00 +0000"),
    )
    bodies["decrypt.co"] = rss(item("BTC moves", "https://decrypt.co/123", "Fri, 11 Dec 2026 13:10:00 -0500"))
    data = news.get_news(settings, now=NOW, refresh=True)
    assert data["failed_sources"] == ["Cointelegraph", "Bitcoin Magazine"]
    assert data["fetched_at"] == "2026-12-11T18:30:00Z" and not data["stale"]
    assert data["items"] == [
        {"title": "BTC moves", "source": "Decrypt", "url": "https://decrypt.co/123", "published_at": "2026-12-11T18:10:00Z"},
        {"title": "Bitcoin & the Fed", "source": "CoinDesk", "url": URL, "published_at": "2026-12-11T18:00:00Z"},
    ]


def test_rejects_non_bitcoin_and_unsafe_or_undated_entries(feeds):
    settings, bodies = feeds
    bodies["www.coindesk.com"] = rss(
        item("Bitcoin Cash update"), item("ETH price"), item("wBTC update"),
        item("BTC no date", when=""),
        item("BTC future", when="Fri, 11 Dec 2026 19:00:00 +0000"),
        item("BTC old", when="Fri, 20 Nov 2026 17:00:00 +0000"),
        item("BTC bad scheme", "javascript:alert(1)"),
        item("BTC bad URL", "https://[bad/name"),
        item("BTC spoofed source", "https://www.coindesk.com@bad.example.com/path"),
        item("BTC spoofed domain", "https://www.coindesk.com.bad.example.com/story"),
        item("BTC backslash", "https://bad.example.com\\@www.coindesk.com/story"),
        item("BTC control", "https://www.coindesk.com/a\nb"),
        item("BTC real", URL + "/valid"),
    )
    assert [row["title"] for row in news.get_news(settings, refresh=True, now=NOW)["items"]] == ["BTC real"]


def test_cache_replay_is_offline_and_staleness_expires(feeds, monkeypatch):
    settings, bodies = feeds
    bodies["www.coindesk.com"] = rss(*(item(f"BTC {i}", f"{URL}/{i}") for i in range(30)))
    data = news.get_news(settings, refresh=True, now=NOW)
    assert len(data["items"]) == 12
    monkeypatch.setattr(news.httpx, "Client", lambda **kwargs: pytest.fail("unexpected network access"))
    assert news.get_news(settings, now=NOW) == data
    assert news.get_news(settings, now=NOW + timedelta(hours=6))["stale"]
    assert news.get_news(settings, now=NOW + timedelta(days=8))["items"] == []


def test_full_failure_keeps_original_fetch_time_and_snapshot(feeds):
    settings, bodies = feeds
    bodies["www.coindesk.com"] = rss(item())
    previous = news.get_news(settings, refresh=True, now=NOW)
    path = settings.raw_dir / "news.json"
    saved = path.read_bytes()
    bodies["www.coindesk.com"] = "<!DOCTYPE rss>" + rss(item("BTC unsafe"))
    bodies["decrypt.co"] = "not XML"
    bodies["cointelegraph.com"] = "x" * (news._MAX_BYTES + 1)
    result = news.get_news(settings, refresh=True, now=NOW + timedelta(minutes=1))
    assert result["stale"] and result["failed_sources"] == list(news.FEEDS)
    assert result["items"] == previous["items"] and result["fetched_at"] == previous["fetched_at"]
    assert path.read_bytes() == saved


def test_damaged_or_tampered_cache(feeds):
    settings, _ = feeds
    assert news.get_news(settings)["items"] == []
    settings.raw_dir.mkdir(parents=True)
    path = settings.raw_dir / "news.json"
    path.write_text("not JSON")
    assert news.get_news(settings)["stale"]
    stamp = NOW.isoformat()
    row = {"url": "javascript:alert(1)", "source": "CoinDesk", "title": "BTC", "published_at": stamp}
    path.write_text(json.dumps({"items": [row], "fetched_at": stamp}))
    assert news.get_news(settings, now=NOW)["items"] == []


@pytest.mark.network
def test_live_news(tmp_path):
    data = news.get_news(Settings(home=tmp_path), refresh=True)
    assert data["items"] and data["fetched_at"], data["failed_sources"]
    assert all(row["url"].startswith("https://") for row in data["items"])
