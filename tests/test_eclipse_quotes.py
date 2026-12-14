"""The dashboard keeps saved closes, current trades and alert deadlines distinct."""

from datetime import datetime

import pytest

from candle.report import fmt
from candle.report.render import _environment
from tests.helpers_report import parse_html
from tests.test_alerts_js import run_js as run_alerts
from tests.test_price_stream_js import NODE, run_js as run_stream


def test_saved_quote_distinguishes_venue_and_hourly_close():
    def render(source):
        html = _environment().get_template("quote.html.j2").render(
            config={"spotPrice": 90123.45},
            market={"exchange": "Binance BTCUSDT", "change_24h": .0123},
            price={"time": {"iso": "2026-12-12T11:00:00Z"}, "source": source},
            fmt=fmt, utc=datetime.fromisoformat,
        )
        return parse_html("<!DOCTYPE html>" + html).text

    for suffix in (", close of the last complete hourly bar", ", last hourly close"):
        text = render("Binance BTCUSDT" + suffix)
        assert "Binance BTCUSDT · hourly close" in text
        assert "+1.23% 24h close" in text and "(Binance)" not in text
    other = render("Coinbase BTC-USD live ticker")
    assert "+1.23% 24h close (Binance)" in other
    assert "Coinbase BTC-USD" in other and "live ticker" not in other


def test_alert_prefill_requires_an_unexpired_one_hour_forecast():
    def render(*windows):
        return _environment().get_template("alerts.html.j2").render(
            intraday={"horizons": windows}, utc=datetime.fromisoformat,
            generated_at=datetime.fromisoformat("2026-12-12T11:00:00Z"),
        )

    missing = _environment().get_template("alerts.html.j2").render(intraday={"origin": "2026-12-12T11:00:00Z"})
    assert 'id="alerts-preset"' not in missing
    one = dict(hours=1, pump_price=101, dump_price=99, target_time="2026-12-12T12:00:00Z")
    four = dict(hours=4, pump_price=104, dump_price=96, target_time="2026-12-12T15:00:00Z")
    tide = _environment().get_template("alerts.html.j2").render(
        intraday=None, tide={"outlook": {"horizons": [four, one]}},
    )
    assert 'value="101.00"' in tide and 'value="99.00"' in tide
    html = render(four, one)
    assert 'value="101.00"' in html and 'value="99.00"' in html
    assert 'data-end="2026-12-12T12:00:00Z"' in html
    for invalid in (four, dict(one, target_time="2026-12-12T11:00:00Z"), dict(one, dump_price=None)):
        html = render(invalid)
        assert 'value="' not in html and 'id="alerts-preset"' not in html


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_offline_trade_gains_a_date_at_utc_midnight_and_resets_on_next_trade():
    run_stream("""
      now = Date.parse("2026-12-12T23:59:58Z");
      const ws = await start();
      ws.emit(tick(1));
      window.offline();
      assert.equal(status.textContent, "As of 23:59:58 UTC");
      advance(2000);
      assert.equal(status.textContent, "As of 12 Dec, 23:59:58 UTC");
      assert.equal(requests.length, 0);
      window.online();
      sockets.at(-1).emit(tick(2));
      assert.equal(status.textContent, "Live · 00:00:00 UTC");
      assert.equal(quotes.length, 2);
    """)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_rest_snapshot_dates_the_fetch_after_resuming_on_another_day():
    run_stream("""
      delete window.WebSocket;
      await start();
      requests[0]("40000");
      await flush();
      assert.equal(status.textContent, "Snapshot · 12:34:56 UTC");
      window.offline();
      now += 86400000;
      document.resume();
      assert.equal(status.textContent, "Snapshot · 12 Dec, 12:34:56 UTC");
      assert(!status.live && status.title.includes("Trade time unknown"));
      assert.equal(quotes.length, 0);
    """)


def test_alert_suggestions_expire_in_an_open_dialog_without_losing_edits():
    run_alerts("""
      let now = Date.parse("2026-12-12T12:59:59Z");
      Date.now = () => now;
      const tab = load(sessionStorage, "2026-12-12T13:00:00Z");
      tab.button.click();
      tab.el("alerts-above").value = "123";
      now += 1000;
      tab.doc.visibilitychange();
      assert.equal(tab.el("alerts-above").value, "123");
      assert.equal(tab.el("alerts-below").value, "");
      assert(tab.el("alerts-preset").hidden && tab.el("alerts-error").textContent);
      assert(!tab.armed() && tab.el("price-alerts").open);
    """)
