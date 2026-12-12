"""Exercise cached market context through the CLI, evaluator and public dashboard."""

import json
from datetime import datetime, timedelta

import httpx
import pandas as pd
import pytest
from typer.testing import CliRunner

from candle import cli, events, intelligence, pipeline
from candle.config import Settings
from candle.data.store import TableStore
from candle.report import render_site

from .helpers_features import hourly_table
from .helpers_report import parse_html
from .test_dashboard_cli import run as dashboard_run
from .test_dashboard_render import dashboard

runner = CliRunner()


def _forbidden(*args, **kwargs):
    pytest.fail("Offline review attempted to refresh a provider")


@pytest.fixture
def cached(tmp_path, dashboard, monkeypatch):
    report, _, bars = dashboard
    now = datetime.fromisoformat(report["generated_at"])
    stamp = report["generated_at"]
    settings = Settings(home=tmp_path)
    monkeypatch.setattr(httpx.Client, "send", _forbidden)
    TableStore(settings.raw_dir, "btc_1h").write(hourly_table(bars.index[0], bars.close), {})
    news = {
        "fetched_at": stamp, "stale": False, "failed_sources": [],
        "items": [{"url": "https://www.coindesk.com/markets/story", "title": "Bitcoin rallies",
                   "published_at": stamp, "source": "CoinDesk"}],
    }
    url = "https://www.bls.gov/schedule/news_release/cpi.htm"
    release = (now + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    sources = {
        "news_sentiment": events.news_sentiment(news, now),
        "economic_calendar": {
            "status": "ok", "as_of": stamp, "source": "BLS", "url": url,
            "values": {"within_24h": 1, "complete": 0},
            "events": [{"time": release, "url": url, "label": "US CPI"}],
        },
        "order_book": {
            "status": "ok", "as_of": stamp, "source": "Spot", "url": "https://api.coinbase.com/",
            "display": "Bid depth <sample>", "note": "Within 1%",
            "values": {"imbalance": .5, "bid_btc": 15., "ask_btc": 5.},
        },
    }
    monkeypatch.setattr(intelligence, "_fetch", lambda *a: sources)
    snapshot = intelligence.get_intelligence(settings, refresh=True, now=now)
    monkeypatch.setattr(intelligence, "_fetch", _forbidden)
    monkeypatch.setattr(pipeline, "get_news", _forbidden)
    monkeypatch.setattr(pipeline, "utc_now", lambda: pd.Timestamp(now))
    monkeypatch.setattr(cli, "_settings", lambda: settings)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr(intelligence, "datetime", Clock)
    return settings, snapshot, news


def test_intelligence_evaluation_cli_is_read_only(cached):
    settings, snapshot, _ = cached
    paths = [settings.raw_dir / "intelligence.json", settings.artifacts_dir / "intelligence.jsonl"]
    saved = [p.read_bytes() for p in paths]
    result = runner.invoke(cli.app, ["intelligence", "--evaluate", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["intelligence"] == snapshot
    scores = data["evaluation"]
    assert scores["observations"] == 1
    assert set(scores["signals"]) == set(intelligence.SIGNALS)
    for item in scores["signals"].values():
        assert [h["hours"] for h in item["horizons"]] == [1, 4, 24]
        assert all(h["n"] == 0 and h["delta_brier"] is None for h in item["horizons"])
    plain = runner.invoke(cli.app, ["intelligence", "--evaluate"])
    assert plain.exit_code == 0, plain.output
    assert "US CPI" in plain.stdout and "Pending" in plain.stdout
    assert [p.read_bytes() for p in paths] == saved
    assert not (settings.artifacts_dir / "ledger.jsonl").exists()
    assert not (settings.artifacts_dir / "shadow.jsonl").exists()


def test_no_update_dashboard_includes_cached_context(cached, dashboard_run):
    settings, snapshot, _ = cached
    dashboard_run.live["intelligence"] = intelligence.get_intelligence(settings)
    result = runner.invoke(cli.app, ["dashboard", "--no-update", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["intelligence"] == snapshot and "internal" not in payload
    assert not dashboard_run.forecasts[-1][1].update


def test_market_and_news_keep_sources_and_scores_out_of_the_forecast(cached, dashboard):
    _, snapshot, news = cached
    report, live, _ = dashboard
    original = render_site(report, live=live, news=news)
    html = render_site(report, live={**live, "intelligence": snapshot}, news=news)
    page = parse_html(html)
    assert "observations-title" in page.ids and "signal-scores" not in page.ids
    market = html.split('<section id="market"', 1)[1].split("</section>", 1)[0]
    assert "Bid depth &lt;sample&gt;" in market and "Unavailable" in market
    assert "Bids 15.00 BTC" in market and "Asks 5.00 BTC" in market
    event, = snapshot["signals"]["economic_calendar"]["events"]
    assert f'data-event-time="{event["time"]}"' in market and event["url"] in market
    assert 'class="ob-tag">Positive</span>' in html
    assert 'data-reading-expiry="' in market
    for doc in (original, html):
        assert "Market intelligence" not in doc.split('<section id="price"', 1)[1].split("</section>", 1)[0]
    assert "observations-title" not in parse_html(render_site(report, live=live)).ids


def test_track_record_has_one_row_per_signal_when_evaluated(cached, dashboard):
    settings, snapshot, news = cached
    report, live, _ = dashboard
    scores = pipeline.intelligence_review(settings, evaluate=True)["evaluation"]
    html = render_site(report, live={**live, "intelligence": snapshot, "intelligence_evaluation": scores}, news=news)
    assert "signal-scores" in parse_html(html).ids
    track = html.split('<section id="track-record"', 1)[1].split("</section>", 1)[0]
    table = track.split('id="signal-scores"', 1)[1].split("<tbody>", 1)[1].split("</tbody>", 1)[0]
    assert table.count("<tr") == len(intelligence.SIGNALS) == 7
    assert "Pending" in table and "None" not in table

