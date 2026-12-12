"""Offline tests for the official US schedules and local headline classifier."""

import json
from datetime import UTC, datetime, timedelta

import httpx

from candle.events import collect_events, economic_calendar, news_sentiment, upcoming

NOW = datetime(2026, 12, 11, 18, tzinfo=UTC)
BLS = "https://www.bls.gov/schedule/news_release/"
FED = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"


def _story(title, index, when=NOW):
    return {
        "title": title, "source": "CoinDesk", "url": f"https://www.coindesk.com/story/{index}",
        "published_at": when.isoformat(),
    }


def _bls(date, time="08:30 AM"):
    return (
        '<table class="release-list"><tr class="release-list-even-row"><td>November 2026</td>'
        f"<td>{date}</td><td>{time}</td></tr></table>"
    )


def _fed(month, date, note=""):
    return (
        f'<div class="fomc-meeting__month"><strong>{month}</strong></div>'
        f'<div class="fomc-meeting__date col-lg-1">{date}</div><div>{note}</div>'
    )


def _client(pages):
    def get(request):
        assert request.method == "GET"
        assert request.extensions["timeout"]["read"] <= 4
        page = pages.get(str(request.url))
        if page is None:
            raise httpx.ConnectTimeout("offline")
        if isinstance(page, httpx.Response):
            return page
        return httpx.Response(200, text=page)

    return httpx.Client(transport=httpx.MockTransport(get), follow_redirects=True)


def test_headlines_are_local_keyword_votes_with_ambiguous_titles_neutral():
    news = {
        "fetched_at": NOW.isoformat(), "stale": False,
        "items": [
            _story("BTC rallies as oil tumbles", 1),
            _story("Bitcoin slides after tech stocks rebound", 2),
            _story("Bitcoin could surge", 3),
            _story("Will BTC crash?", 4),
            _story("Bitcoin does not fall", 5),
            _story("BTC gains and losses", 6),
            _story("Bitcoin ETF inflows hit a record", 7),
            _story("Bitcoin ETF inflows hit a record!", 8),
        ],
    }
    tone = news_sentiment(news, NOW)
    assert tone["status"] == "ok" and tone["as_of"] == "2026-12-11T18:00:00Z"
    assert [s["score"] for s in tone["stories"]] == [1, -1, 0, 0, 0, 0, 1]
    assert tone["values"] == {"count": 7, "positive": 2, "negative": 1, "neutral": 4, "score": 1 / 7}
    assert news_sentiment(news, NOW + timedelta(hours=6))["status"] == "stale"
    assert news_sentiment({**news, "stale": True}, NOW)["status"] == "stale"
    assert news_sentiment(news, NOW + timedelta(days=1))["status"] == "unavailable"


def test_untrusted_or_future_stories_are_rejected():
    bad = [
        _story("BTC rises", 0, NOW + timedelta(seconds=1)), _story("Altcoins rally", 1),
        _story("Bitcoin Cash slides", 2), {**_story("BTC rallies", 3), "url": "javascript:alert(1)"},
        {"title": "BTC gains", "published_at": "unknown"}, None,
    ]
    news = {"items": bad, "fetched_at": NOW.isoformat()}
    assert news_sentiment(news, NOW)["stories"] == []
    assert news_sentiment({}, NOW)["status"] == "unavailable"
    assert news_sentiment({**news, "items": [_story("BTC falls", 4)]}, NOW - timedelta(seconds=1))["values"] == {}


def test_bls_and_fed_calendar_dates_and_eastern_daylight_time():
    pages = {
        BLS + "ppi.htm": _bls("Dec. 15, 2026") * 2,
        BLS + "cpi.htm": _bls("Dec. 10, 2026") + _bls("Jan. 13, 2027") + _bls("May 12, 2027"),
        BLS + "empsit.htm": _bls("Feb. 31, 2027") + _bls("Jan. 08, 2027"),
        FED: (
            "<h4>2026 FOMC Meetings</h4>" + _fed("December", "8-9*")
            + "<h4>2027 FOMC Meetings</h4>" + _fed("January", "26-27")
            + _fed("March", "16-17*") + _fed("Jul/Aug", "31-1")
            + _fed("October", "26-27", "Monetary Policy Strategy Meeting")
        ),
    }
    with _client(pages) as client:
        result = collect_events(client, NOW, {"items": []})
    json.dumps(result, allow_nan=False)
    calendar = result["economic_calendar"]
    assert calendar["status"] == "ok" and calendar["as_of"] == "2026-12-11T18:00:00Z"
    assert calendar["values"] == {"complete": 1, "count": 7, "within_24h": 0, "within_7d": 1, "hours_to_next": 91.5}
    assert [(e["label"], e["time"]) for e in calendar["events"]] == [
        ("US PPI", "2026-12-15T13:30:00Z"),
        ("US jobs report", "2027-01-08T13:30:00Z"),
        ("US CPI", "2027-01-13T13:30:00Z"),
        ("FOMC statement", "2027-01-27T19:00:00Z"),
        ("FOMC statement", "2027-03-17T18:00:00Z"),
        ("US CPI", "2027-05-12T12:30:00Z"),
        ("FOMC statement", "2027-08-01T18:00:00Z"),
    ]
    assert calendar["events"][3]["url"] == FED
    assert upcoming(calendar, NOW + timedelta(days=7))["values"]["complete"] == 1
    assert result["news_sentiment"]["status"] == "unavailable"


def test_times_are_recomputed_for_cached_schedules_and_bad_links_removed():
    with _client({BLS + "cpi.htm": _bls("Dec. 12, 2026", "01:00 PM")}) as client:
        calendar = economic_calendar(client, NOW)
    assert "Missing schedules" in calendar["note"]
    assert calendar["values"]["within_24h"] == 1
    later = upcoming({**calendar, "status": "stale"}, NOW + timedelta(hours=20))
    assert later["values"]["hours_to_next"] == 4
    assert calendar["values"]["complete"] == later["values"]["complete"] == 0
    assert later["status"] == "stale" and later["as_of"] == calendar["as_of"]
    assert upcoming(calendar, NOW + timedelta(hours=24))["status"] == "unavailable"
    assert calendar["values"]["hours_to_next"] == 24
    forged = {**calendar["events"][0], "url": "javascript:alert(1)"}
    assert upcoming({**calendar, "events": [forged]}, NOW)["events"] == []


def test_empty_calendar_is_explicit_and_independent_of_news():
    pages = {
        FED: "x" * (512 * 1024 + 1), BLS + "cpi.htm": "not a schedule",
        BLS + "ppi.htm": httpx.Response(302, headers={"Location": "https://example.com/"}),
    }
    with _client(pages) as client:
        result = collect_events(client, NOW, {"items": [_story("BTC jumps", 0)], "fetched_at": NOW.isoformat()})
    assert result["economic_calendar"]["status"] == "unavailable"
    assert result["economic_calendar"]["events"] == []
    assert result["news_sentiment"]["values"]["positive"] == 1

