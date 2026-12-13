# BTC perpetual funding

The offline cache contains 6,914 [Binance BTCUSDT funding settlements](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History)
from 10 September 2019 at 08:00 through 31 December 2025 at 16:00 UTC, inclusive.
All 6,913 intervals were eight hours. There were no duplicate timestamps or missing rates.
This audit used only rows dated through 31 December 2025.

The [collector](../../src/candle/data/sources/binance.py) floors the funding time to the minute.
Following the [availability rule](../../src/candle/features/availability.py), the lab waits
one minute after that timestamp. This is an assumption about publication delay.
The cache lacks historical receipt times and revision records. A settlement at 08:00
can first enter an hourly signal at 09:00. It expires after the 16:00 close, even if
the next observation never arrives. The lab uses a tighter expiry than the general
three-day allowance. All windows require consecutive valid settlements.

| Column | Definition | First hourly close in UTC |
| --- | --- | --- |
| `perp_funding_bps` | Latest settled rate × 10,000 | 2019-09-10 09:00 |
| `perp_funding_1d_bps` | Sum of last three rates in basis points | 2019-09-11 01:00 |
| `perp_funding_dev_7d_bps` | Latest rate minus median of 21 preceding rates, in basis points | 2019-09-17 09:00 |
| `perp_funding_negative_share_7d` | Fraction of last 21 rates below zero | 2019-09-17 01:00 |

The raw parquet inventory contains no historical open interest, synchronized perpetual
and spot prices for basis, or liquidations. The [live collectors](../../src/candle/market_depth.py)
sample OKX open interest and up to 1,000 recent Deribit fills. Those samples may overlap.
[Deribit](https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_instrument)
also documents delayed publication for some trades. Historical testing would require
receipt times and deduplicated trade coverage. The lab excludes these feeds and leaves
unavailable funding values missing.
