"""Market context must retain honest observation times, including during outages."""

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from candle import intelligence
from candle.config import Settings

NOW = datetime(2026, 12, 11, 22, tzinfo=UTC)
MINUTE = timedelta(minutes=1)
BLS = "https://www.bls.gov/schedule/news_release/cpi.htm"


def _iso(dt):
    return dt.isoformat().replace("+00:00", "Z")


def _reading(key, stamp=NOW):
    return {
        "status": "ok", "display": "example reading", "note": "not for research log",
        "source": "example venue", "url": "https://www.okx.com/example",
        "as_of": _iso(stamp), "values": {intelligence.SIGNALS[key][1]: 0.25},
    }


def _paths(settings):
    return settings.raw_dir / "intelligence.json", settings.artifacts_dir / "intelligence.jsonl"


def _archive_rows(settings):
    return [json.loads(line) for line in _paths(settings)[1].read_bytes().splitlines()]


@pytest.fixture
def settings(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("unexpected HTTP request")

    monkeypatch.setattr(httpx.Client, "send", no_network)
    return Settings(tmp_path)


def _respond(monkeypatch, responses):
    monkeypatch.setattr(intelligence, "_fetch", lambda *args: responses)


def test_offline_miss_and_replay_never_create_mutate_or_fetch(settings, monkeypatch):
    get = intelligence.get_intelligence
    assert get(settings, now=NOW) is None
    assert not list(settings.home.iterdir())
    _respond(monkeypatch, {"order_book": _reading("order_book")})
    issued = get(settings, now=NOW, refresh=True)
    cache, log = _paths(settings)
    saved = cache.read_bytes(), log.read_bytes()

    def no_fetch(*args, **kwargs):
        pytest.fail("offline replay may not construct a client or contact a provider")

    monkeypatch.setattr(intelligence.httpx, "Client", no_fetch)
    assert get(settings, now=NOW - MINUTE) is None
    assert get(settings, now=NOW) == issued
    lifetime = intelligence.SIGNALS["order_book"][2] * MINUTE
    later = get(settings, now=NOW + lifetime)
    assert later["observed_at"] == issued["observed_at"]
    assert later["signals"]["order_book"] == {**issued["signals"]["order_book"], "status": "stale"}
    assert (cache.read_bytes(), log.read_bytes()) == saved


def test_failed_refresh_keeps_stale_reading_out_of_research_log(settings, monkeypatch):
    _respond(monkeypatch, {"order_book": _reading("order_book")})
    first = intelligence.get_intelligence(settings, now=NOW, refresh=True)
    _respond(monkeypatch, {"open_interest": _reading("open_interest", NOW + MINUTE)})
    second = intelligence.get_intelligence(settings, now=NOW + MINUTE, refresh=True)
    stale = second["signals"]["order_book"]
    assert stale == {**first["signals"]["order_book"], "status": "stale"}
    assert second["signals"]["open_interest"]["status"] == "ok"
    assert second["signals"]["liquidations"]["values"] == {}
    first_row, next_row = _archive_rows(settings)
    assert set(first_row["signals"]) == {"order_book"}
    assert set(next_row["signals"]) == {"open_interest"}
    assert intelligence.get_intelligence(settings, now=NOW + 2 * MINUTE) == second


def test_partial_outage_preserves_other_providers_and_rechecks_on_schedule(settings, monkeypatch):
    calls = []

    def provider(key):
        def collect(client, now):
            calls.append(key)
            if key == "order_book":
                raise RuntimeError("venue down")
            if key == "economic_calendar":
                return {"status": "unavailable"}
            return _reading(key, now)
        return collect

    for key in ("order_book", "open_interest", "liquidations"):
        monkeypatch.setattr(intelligence.market_depth, key, provider(key))
    monkeypatch.setattr(intelligence.flows, "collect_etf_flows", provider("etf_flows"))
    monkeypatch.setattr(intelligence.flows, "collect_large_transfers", provider("large_transfers"))
    monkeypatch.setattr(intelligence.events, "economic_calendar", provider("economic_calendar"))
    monkeypatch.setattr(intelligence.events, "news_sentiment", provider("news_sentiment"))
    get = intelligence.get_intelligence
    first = get(settings, refresh=True, now=NOW)
    assert first["signals"]["order_book"]["status"] == "unavailable"
    assert first["signals"]["liquidations"]["status"] == "ok"
    next_check = get(settings, refresh=True, now=NOW + 10 * MINUTE)
    for key in ("large_transfers", "etf_flows"):
        assert next_check["signals"][key]["checked_at"] == _iso(NOW)
    assert next_check["signals"]["open_interest"]["checked_at"] == _iso(NOW + 10 * MINUTE)
    get(settings, refresh=True, now=NOW + 60 * MINUTE)
    assert calls.count("order_book") == calls.count("open_interest") == 3
    assert calls.count("large_transfers") == 2 and calls.count("etf_flows") == 1


def test_real_clock_records_when_requests_finish(settings, monkeypatch):
    finished = NOW + timedelta(seconds=9)

    class Clock(datetime):
        current = NOW

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    def fetch(client, start, news, previous):
        assert start == NOW
        Clock.current = finished
        return {"open_interest": _reading("open_interest", NOW - MINUTE)}

    monkeypatch.setattr(intelligence, "datetime", Clock)
    monkeypatch.setattr(intelligence, "_fetch", fetch)
    snapshot = intelligence.get_intelligence(settings, refresh=True)
    row, = _archive_rows(settings)
    assert snapshot["observed_at"] == row["observed_at"] == _iso(finished)
    assert row["signals"]["open_interest"]["checked_at"] == _iso(finished)
    assert row["signals"]["open_interest"]["as_of"] == _iso(NOW - MINUTE)
    assert intelligence.get_intelligence(settings, now=NOW) is None


def test_cache_rejects_missing_or_impossible_receipt_times(settings, monkeypatch):
    _respond(monkeypatch, {"order_book": _reading("order_book"), "open_interest": _reading("open_interest")})
    snapshot = intelligence.get_intelligence(settings, refresh=True, now=NOW)
    cache, _ = _paths(settings)
    del snapshot["signals"]["order_book"]["checked_at"]
    snapshot["signals"]["open_interest"]["checked_at"] = _iso(NOW + MINUTE)
    cache.write_text(json.dumps(snapshot))
    replay = intelligence.get_intelligence(settings, now=NOW + 2 * MINUTE)
    assert replay is None or all(item["status"] == "unavailable" for item in replay["signals"].values())


@pytest.mark.parametrize("value", [True, None, "0", -1.01, 1.01, float("nan"), float("inf")])
def test_invalid_signal_cannot_enter_cache_or_log(settings, monkeypatch, value):
    reading = _reading("order_book")
    reading["values"]["imbalance"] = value
    _respond(monkeypatch, {
        "order_book": reading,
        "liquidations": _reading("liquidations", NOW + timedelta(days=1)),
        "open_interest": {**_reading("open_interest"), "as_of": "2026-12-11T21:59:59"},
    })
    snapshot = intelligence.get_intelligence(settings, refresh=True, now=NOW)
    assert all(item["status"] == "unavailable" for item in snapshot["signals"].values())
    assert _archive_rows(settings)[0]["signals"] == {}
    assert json.loads(json.dumps(snapshot, allow_nan=False)) == snapshot


def test_cache_cannot_supply_untrusted_links_or_fabricated_events(settings, monkeypatch):
    story = {"label": "Positive", "score": 1, "url": "https://www.coindesk.com/example"}
    calendar = {**_reading("economic_calendar"), "events": [
        {"label": "US CPI", "url": BLS, "time": _iso(NOW + MINUTE)},
        {"label": "US CPI", "url": "https://www.bls.gov/other", "time": _iso(NOW + 2 * MINUTE)},
        {"label": "US CPI", "url": BLS, "time": _iso(NOW - MINUTE)},
    ]}
    _respond(monkeypatch, {
        "economic_calendar": calendar,
        "open_interest": _reading("open_interest"),
        "news_sentiment": {**_reading("news_sentiment"), "stories": [story]},
    })
    snapshot = intelligence.get_intelligence(settings, now=NOW, refresh=True)
    cache, _ = _paths(settings)
    snapshot["signals"]["open_interest"]["url"] = "https://www.okx.com.example.org/example"
    snapshot["signals"]["news_sentiment"]["stories"].extend([
        {**story, "url": "https://www.coindesk.com.example.org/story"},
        {**story, "url": "file:///tmp/invalid"},
        {**story, "label": "Other"},
    ])
    cache.write_text(json.dumps(snapshot))
    items = intelligence.get_intelligence(settings, now=NOW)["signals"]
    assert items["open_interest"]["url"] == ""
    assert items["news_sentiment"]["stories"] == [story]
    assert len(items["economic_calendar"]["events"]) == 1
    later = intelligence.get_intelligence(settings, now=NOW + MINUTE)["signals"]
    assert later["economic_calendar"]["status"] == "unavailable"


def test_torn_tail_isolated_and_archive_contains_only_timestamped_values(settings, monkeypatch):
    cache, log = _paths(settings)
    log.parent.mkdir(parents=True)
    original = b'{"format":1,"torn":'
    log.write_bytes(original)
    _respond(monkeypatch, {"order_book": _reading("order_book")})
    saved = intelligence.get_intelligence(settings, refresh=True, now=NOW)
    first = log.read_bytes()
    assert first.startswith(original + b"\n")
    row = json.loads(first.splitlines()[-1])
    assert row["observed_at"] == saved["observed_at"]
    assert set(row["signals"]["order_book"]) == {"as_of", "checked_at", "expires_at", "values"}
    assert b"example venue" not in first and b"https:" not in first and b"not for research log" not in first
    cache.write_bytes(b"{")
    assert intelligence.get_intelligence(settings, now=NOW) is None
    intelligence.get_intelligence(settings, refresh=True, now=NOW + MINUTE)
    assert log.read_bytes().startswith(first) and len(log.read_bytes().splitlines()) == 3


@pytest.mark.parametrize("failure", ["_archive", "_atomic_write"])
def test_write_failure_in_one_store_preserves_the_other_and_current_result(settings, monkeypatch, failure):
    def fail(*args):
        raise OSError("no space")

    _respond(monkeypatch, {"order_book": _reading("order_book")})
    monkeypatch.setattr(intelligence, failure, fail)
    result = intelligence.get_intelligence(settings, now=NOW, refresh=True)
    assert result["signals"]["order_book"]["status"] == "ok"
    cache, log = _paths(settings)
    assert cache.exists() == (failure != "_atomic_write")
    assert log.exists() == (failure != "_archive")
