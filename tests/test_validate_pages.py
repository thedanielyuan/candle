"""Publication guards run against the real template, without live requests."""

from datetime import datetime, timedelta

import pandas as pd
import pytest

from candle.market import market_snapshot
from candle.report import render_site, sample_report_data
from scripts.validate_pages import validate


@pytest.fixture(scope="module")
def snapshot():
    report = sample_report_data(seed=0)
    stamp = report["forecast"]["origin"]
    price = report["forecast"]["origin_price"]
    hourly = pd.DataFrame(
        dict(open=price, high=price, low=price, close=price, volume=1.0),
        index=pd.date_range(end=stamp, periods=800, freq="h"),
    )
    market = market_snapshot({"btc_1h": hourly}, pd.Timestamp(stamp))
    market["exchange"] = "Bitstamp BTC/USD"
    news = {
        "fetched_at": stamp, "stale": False, "failed_sources": [],
        "items": [{"source": "CoinDesk", "published_at": stamp, "url": "https://www.coindesk.com/users/btc",
                   "title": "Bitcoin users warned about password and API key theft <script>alert(1)</script>"}],
    }
    html = render_site(report, live={"market": market}, news=news)
    return html, datetime.fromisoformat(stamp)


@pytest.fixture
def page(tmp_path, snapshot):
    site = tmp_path / "site"
    site.mkdir()
    path = site / "index.html"
    path.write_text(snapshot[0], encoding="utf-8")
    return path


def test_current_dashboard_accepts_ordinary_headline_text(page, snapshot):
    _, origin = snapshot
    assert validate(page, now=origin + timedelta(minutes=59)) == origin.strftime("%Y-%m-%dT%H:00:00Z")


@pytest.mark.parametrize("hours", [-1, 1])
def test_rejects_future_or_older_forecast(page, snapshot, hours):
    with pytest.raises(ValueError, match="current UTC hour"):
        validate(page, now=snapshot[1] + timedelta(hours=hours))


@pytest.mark.parametrize("problem", ["extra", "wrong-name", "symlink", "symlink-dir"])
def test_only_one_regular_index_in_its_own_directory(page, snapshot, tmp_path, problem):
    if problem == "extra":
        (page.parent / ".env").touch()
    elif problem == "wrong-name":
        page = page.rename(page.with_name("latest.html"))
    elif problem == "symlink":
        page.symlink_to(page.rename(tmp_path / "other.html"))
    else:
        (tmp_path / "alias").symlink_to(page.parent, target_is_directory=True)
        page = tmp_path / "alias" / "index.html"
    with pytest.raises(ValueError, match="single regular index"):
        validate(page, now=snapshot[1])


@pytest.mark.parametrize(("before", "after"), [
    ("<title>", "<title>Report "),
    ('href="#market"', 'href="#other"'),
    ('id="price-series">', 'id="price-series">invalid'),
    ('id="projection"', 'id="unknown"'),
    ('id="site-config"', 'id="not-config"'),
    ("<script>", '<script src="https://example.org/external.js">'),
    ("</body>", "<script>extra()</script></body>"),
    ("</body>", "/Users/person/Projects/candle/data</body>"),
    ("</body>", "file:///home/person/.env</body>"),
    ("</body>", "ghp_" + "z" * 36 + "</body>"),
    ("</body>", "-----BEGIN OPENSSH PRIVATE KEY-----</body>"),
    ("</body>", "api_key=abc123456789</body>"),
    ("</html>", ""),
])
def test_rejects_incomplete_or_private_output(page, snapshot, before, after):
    html, origin = snapshot
    assert before in html
    page.write_text(html.replace(before, after), encoding="utf-8")
    with pytest.raises(ValueError):
        validate(page, now=origin)
