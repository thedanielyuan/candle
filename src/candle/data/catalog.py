"""The registry of raw tables: :data:`SOURCES` maps each table name to its :class:`SourceSpec`.

Staleness limits (``stale_after``) are measured from the newest record's native stamp and
leave room for each source's normal publication delay:

========================  =======  ==========================================================
table                     limit    normal age of the newest stamp right after an update
========================  =======  ==========================================================
``btc_1h``                3 h      1-2 h (stamp = bar open; the bar closes an hour later)
``dvol``                  3 h      1-2 h (same)
``funding``               12 h     0-8 h (one funding every 8 h)
``fng``                   50 h     0-25 h (published just after 00:00 UTC)
``btc_1d_bitstamp``       50 h     24-48 h (stamp = day open)
``stablecoins``           72 h     24-48 h
``onchain``               72 h     24-48 h (on-chain fields lag further; price fields do not)
``wiki``                  96 h     48-72 h (Wikimedia publishes a day's views the next day)
``macro``                 120 h    up to ~4 days over weekends and market holidays
========================  =======  ==========================================================
"""

from __future__ import annotations

import pandas as pd

from .sources import alternative, binance, bitstamp, btc_hourly, coinmetrics, defillama, deribit, wikimedia, yahoo
from .spec import Rules, SourceSpec

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
ZERO = pd.Timedelta(0)

_PRICES = ("open", "high", "low", "close")

SOURCES: dict[str, SourceSpec] = {
    spec.name: spec
    for spec in (
        SourceSpec(
            name="btc_1h",
            required=True,
            description="Binance spot BTCUSDT 1-hour bars (Bitstamp BTC/USD fallback), stamped at bar open",
            columns=binance.BTC_1H_COLUMNS,
            fetch=btc_hourly.fetch_btc_1h,
            record_span=HOUR,
            overlap=3 * HOUR,
            stale_after=3 * HOUR,
            grid=HOUR,
            rules=Rules(
                required=_PRICES + ("volume",),
                positive=_PRICES,
                nonnegative=("volume", "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume"),
                ohlc=True,
            ),
        ),
        SourceSpec(
            name="btc_1d_bitstamp",
            required=False,
            description="Bitstamp BTC/USD daily bars from 2011-08-18, stamped at the 00:00 UTC open",
            columns=bitstamp.DAILY_COLUMNS,
            fetch=bitstamp.fetch_daily,
            record_span=DAY,
            overlap=3 * DAY,
            stale_after=50 * HOUR,
            grid=DAY,
            rules=Rules(required=_PRICES + ("volume",), positive=_PRICES, nonnegative=("volume",), ohlc=True),
        ),
        SourceSpec(
            name="onchain",
            required=False,
            description="Coin Metrics community daily BTC metrics, stamped at the UTC day described",
            columns=coinmetrics.ONCHAIN_COLUMNS,
            fetch=coinmetrics.fetch_onchain,
            record_span=DAY,
            overlap=10 * DAY,
            stale_after=72 * HOUR,
            grid=DAY,
            rules=Rules(positive_cells=("PriceUSD", "CapMrktCurUSD")),
        ),
        SourceSpec(
            name="funding",
            required=False,
            description="Binance USD-M BTCUSDT perpetual funding rate per 8 h, stamped at funding time",
            columns=binance.FUNDING_COLUMNS,
            fetch=binance.fetch_funding,
            record_span=ZERO,
            overlap=24 * HOUR,
            stale_after=12 * HOUR,
            grid=8 * HOUR,
            rules=Rules(required=("funding_rate",), bounds={"funding_rate": (-1.0, 1.0)}),
        ),
        SourceSpec(
            name="dvol",
            required=False,
            description="Deribit BTC DVOL implied-volatility index (annualized %), hourly candles stamped at open",
            columns=deribit.DVOL_COLUMNS,
            fetch=deribit.fetch_dvol,
            record_span=HOUR,
            overlap=3 * HOUR,
            stale_after=3 * HOUR,
            grid=HOUR,
            rules=Rules(required=_PRICES, positive=_PRICES, ohlc=True),
        ),
        SourceSpec(
            name="fng",
            required=False,
            description="alternative.me Crypto Fear & Greed index (0-100), stamped at 00:00 UTC of its day",
            columns=alternative.FNG_COLUMNS,
            fetch=alternative.fetch_fng,
            record_span=ZERO,
            overlap=3 * DAY,
            stale_after=50 * HOUR,
            grid=DAY,
            rules=Rules(required=("value",), bounds={"value": (0.0, 100.0)}),
        ),
        SourceSpec(
            name="macro",
            required=False,
            description="Yahoo daily closes (spx, nasdaq, dxy, vix, gold, us10y %), stamped at the session date",
            columns=yahoo.MACRO_COLUMNS,
            fetch=yahoo.fetch_macro,
            record_span=ZERO,
            overlap=10 * DAY,
            stale_after=120 * HOUR,
            grid=None,
            rules=Rules(positive_cells=yahoo.MACRO_COLUMNS),
            resume_per_column=True,
        ),
        SourceSpec(
            name="stablecoins",
            required=False,
            description="DefiLlama total USD-pegged stablecoin supply, stamped at 00:00 UTC of its day",
            columns=defillama.STABLECOIN_COLUMNS,
            fetch=defillama.fetch_stablecoins,
            record_span=DAY,
            overlap=3 * DAY,
            stale_after=72 * HOUR,
            grid=DAY,
            rules=Rules(required=("total_usd",), positive=("total_usd",)),
        ),
        SourceSpec(
            name="wiki",
            required=False,
            description="Daily en.wikipedia pageviews of the article 'Bitcoin' (human users), stamped at the day",
            columns=wikimedia.WIKI_COLUMNS,
            fetch=wikimedia.fetch_wiki,
            record_span=DAY,
            overlap=3 * DAY,
            stale_after=96 * HOUR,
            grid=DAY,
            rules=Rules(required=("views",), nonnegative=("views",)),
        ),
    )
}
