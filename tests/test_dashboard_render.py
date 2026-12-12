"""The dashboard uses a single forecast origin and never needs live services to render."""

import copy
import json
import re

import pandas as pd
import pytest

from candle.core import utc_index
from candle.intraday import forecast_intraday
from candle.market import market_snapshot, price_history
from candle.report import render_site, sample_report_data
from tests.helpers_report import parse_html


@pytest.fixture(scope="module")
def dashboard():
    report = sample_report_data(seed=0)
    origin = pd.Timestamp(report["forecast"]["origin"])
    price = report["forecast"]["origin_price"]
    hourly = pd.DataFrame(
        {"open": price, "high": price * 1.01, "low": price * .99, "close": price, "volume": 7.0},
        index=utc_index(pd.date_range(end=origin, periods=3300, freq="h")),
    )
    market = market_snapshot({"btc_1h": hourly}, origin)
    market["exchange"] = "Bitstamp BTC/USD"
    live = {"market": market, "intraday": forecast_intraday(hourly, as_of=origin)}
    return report, live, hourly


def test_dashboard_keeps_forecasts_news_and_history_distinct(dashboard):
    report, live, _ = dashboard
    stamp = live["market"]["as_of"]
    news = {
        "fetched_at": stamp, "stale": True, "failed_sources": ["Decrypt"],
        "items": [
            {"source": "CoinDesk", "published_at": stamp, "url": f"https://www.coindesk.com/news/{i}",
             "title": f"BTC {i} <script>alert(1)</script>"} for i in range(6)
        ],
    }
    html = render_site(report, live=live, news=news)
    page = parse_html(html)
    assert "BTC 5" in page.text and "More headlines (2)" in page.text
    assert "<script>alert(1)" not in html and html.count('rel="noopener noreferrer"') == 6
    assert report["forecast"]["origin"] == stamp == live["intraday"]["origin"]
    scripts = {attrs.get("id"): body for attrs, body in page.scripts}
    history = json.loads(scripts["price-series"])
    assert history == live["market"]["history"]
    for row in live["intraday"]["horizons"]:
        assert f'data-end="{row["target_time"]}"' in html
        assert f'Pump +{row["threshold"]:.0%}' in page.text
        assert f'Dump −{row["threshold"]:.0%}' in page.text
    assert "Baseline Brier" in page.text and "Price alerts" in page.text
    assert "Forecast" in page.text and "Bitcoin news" in page.text
    assert render_site(report, live=live, news=news) == html
    # The ordinary site renderer should never inherit any extra assets through its cache.
    assert "price-series" not in render_site(report)


def test_missing_intraday_and_news_leave_a_working_market_page(dashboard):
    report, live, _ = dashboard
    html = render_site(report, live={**live, "intraday": None})
    page = parse_html(html)
    assert "Intraday estimates need" in page.text and "No recent Bitcoin headlines" in page.text
    assert "price-history" in page.ids and "alert-button" in page.ids
    assert "Median forecast" in page.text and "Baseline Brier" not in page.text
    assert "NaN" not in page.text and "None" not in page.text


def test_forecast_is_first_and_uses_closing_odds(dashboard):
    report, live, _ = dashboard
    html = render_site(report, live=live)
    page = parse_html(html)
    nav = html.split('<nav class="tabs"', 1)[1].split("</nav>", 1)[0]
    assert re.findall(r'href="#([a-z-]+)"', nav) == ["price", "market", "news", "track-record"]
    price = html.split('<section id="price"', 1)[1].split("</section>", 1)[0]
    assert price.index("data-live-price") < price.index("Slight upward lean") < price.index('id="forecast-chart"')
    assert "51% chance of closing above $92,400" in price
    assert "Sharp move risk" not in price and "Bitcoin news" not in price
    assert re.findall(r'data-days="(\d+)"', price) == ["1", "7", "30"]
    assert re.findall(r'data-outlook="(\d+)"', price) == ["1", "7", "30"]
    assert 'data-target="2026-12-12T00:00:00Z"' in price
    scripts = {attrs.get("id"): body for attrs, body in page.scripts}
    projection = json.loads(scripts["projection"])
    assert projection[0] == [live["market"]["price"]] * 3
    for days in (1, 7, 30):
        card = price.split(f'data-outlook="{days}"', 1)[1].split("</article>", 1)[0]
        assert re.findall(r"<strong>(.*?)</strong>", card) == [
            f"${int(value / 100 + .5) * 100:,}" for value in projection[days]
        ]


def test_downward_or_even_odds_use_the_forecast_close(dashboard):
    report, live, _ = dashboard
    report = copy.deepcopy(report)
    report["forecast"]["horizons"][0]["prob_up"] = 0.48
    report["forecast"]["horizons"][1]["prob_up"] = 0.5
    page = parse_html(render_site(report, live=live))
    assert "Slight downward lean" in page.text
    assert "52% chance of closing at or below $92,400" in page.text
    assert "Even odds" in page.text


def test_missing_forecast_stays_unavailable_even_when_chart_can_interpolate(dashboard):
    report, live, _ = dashboard
    report = copy.deepcopy(report)
    report["forecast"]["horizons"][1].update(log_return_quantiles=None, prob_up=None, note="No weekly model")
    html = render_site(report, live=live)
    week = html.split('data-outlook="7"', 1)[1].split("</article>", 1)[0]
    assert 'data-available="false"' in week and "No weekly model" in week
    assert "Median forecast" not in week and "chance of closing" not in week


def test_mixed_closing_times_are_rejected(dashboard):
    report, live, _ = dashboard
    other = {**live["intraday"], "origin": "2000-01-01T00:00:00Z"}
    with pytest.raises(ValueError, match="same closing time"):
        render_site(report, live={**live, "intraday": other})


def test_price_export_preserves_ohlcv_and_excludes_the_unfinished_bar(dashboard):
    report, live, hourly = dashboard
    origin = pd.Timestamp(report["forecast"]["origin"])
    older = hourly.iloc[:2].copy()
    older.index = pd.date_range(end=hourly.index[0], periods=2, freq="D")
    older["close"] = [40.0, 60.0]
    raw = {"btc_1h": hourly, "btc_1d_bitstamp": older}
    frame = price_history(raw, origin, "Binance BTCUSDT")
    assert len(frame) == len(hourly)
    assert frame.index[0] == hourly.index[0] and frame.index[-1] == origin
    assert frame.iloc[0]["market"] == "Bitstamp BTC/USD" and frame.iloc[0]["close"] == 40
    assert frame.iloc[0]["period"] == "1d" and frame.iloc[-1]["period"] == "1h"
    assert frame.iloc[-1]["close"] == live["market"]["price"] and frame.iloc[-1]["volume_btc"] == 7
    assert frame.index.is_monotonic_increasing and frame.index.is_unique

