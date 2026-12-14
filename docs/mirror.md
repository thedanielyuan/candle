# Mirror · Bitcoin closing prices

Mirror estimates the distribution of the **Binance BTC/USDT closing price**.
It learns from the relationship between aggressive buying or selling and the
price that the market reached. The implementation in [mirror.py](../src/candle/mirror.py)
uses NumPy and pandas. It trains locally from raw candles, with no pretrained
weights or forecasts from other models.

## Run it

```sh
.venv/bin/candle mirror
.venv/bin/candle mirror --no-update --json
.venv/bin/candle mirror --as-of 2026-12-13T16:00Z
```

The first command refreshes only `btc_1h`. The others read the local cache.
The forecast starts at the last whole UTC hour at or before the requested time.
The command requires that exact completed bar. It leaves the dashboard, public
site and live ledgers unchanged. Run it again after a new close for a new estimate.

## Forecast recorded on 13 December 2026

The [Binance hourly candle](https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval=1h&startTime=1797174000000&limit=1)
closed at **47,861.15 USDT at 16:00 UTC**. Mirror v1 generated these estimates
at 16:39 UTC using data through that close. Part of the first hour had already
elapsed. USDT prices can differ from USD prices.

| Window | Deadline (UTC) | Median (USDT) | Central 80% (USDT) | Chance above 47,861.15 |
| --- | --- | ---: | ---: | ---: |
| 1 hour | 13 Dec 2026, 17:00 | 47,876 | 47,592–48,133 | 53.1% |
| 4 hours | 13 Dec 2026, 20:00 | 47,869 | 47,342–48,388 | 50.9% |
| 24 hours | 14 Dec 2026, 16:00 | 47,889 | 45,648–49,963 | 50.8% |
| 7 days | 20 Dec 2026, 16:00 | 47,921 | 42,394–53,819 | 50.7% |
| 30 days | 12 Jan 2027, 16:00 | 47,838 | 33,766–64,892 | 49.9% |

The 24-hour median is only 28 USDT above the starting close. The uncertainty
spans several thousand USDT, so this forecast gives little reason to favor a
direction. Prices can leave the range during the window and still close inside it.

## How Mirror learns

For each horizon of `h` hours, Mirror measures two things over the preceding
`h` hours of [Binance trades aggregated into candles](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/rest-api/market).

* **Pressure** measures buyer-initiated BTC volume minus seller-initiated BTC
  volume. Mirror divides it by 12% of the root sum of squared hourly volumes.
  This discounts apparent persistence when one hour dominates trading.
* **Response** combines the log move from the opening price with twice the
  log distance from the volume-weighted average price. Mirror divides that sum
  by the root sum of squared hourly log high-to-low ranges.

Mirror applies `tanh` to each measure to bound it between −1 and 1. Each
observation contributes to neighboring cells on a three-by-three grid. For
example, pressure of +0.8 puts 80% of its weight on buying and 20% on neutral.
The same rule applies to the price response.

Each cell learns the full distribution of subsequent log returns. Mirror also
records the sign-reversed return in the opposite cell. This assumes buying and
selling can have symmetric effects and can miss sustained directional trends.
Each cell shares a symmetric pool of returns with total weight `64 × h` to
reduce the influence of sparse patterns and overlapping training outcomes.

To compare periods of different volatility, Mirror scales returns by trailing
hourly ranges and a calendar adjustment fitted only on training data. The most
recent hours matter more for short horizons. For horizons up to a day it learns
typical move sizes by time of week. It combines cell distributions using the
latest pressure and response, rescales to current conditions and converts back
to prices. The 10th, 50th and 90th percentiles and the chance of closing above
the starting price all come from that single distribution.

## Historical checks

Each monthly fit includes only outcomes that ended at least 24 hours before
the first of that month. It uses up to three years of history for 1 and 4 hours
and six years for longer windows. Test windows start at the supplied UTC time
and advance by the horizon. No windows overlap within a horizon. Gaps and
invalid bars exclude affected inputs and outcomes.

```sh
.venv/bin/candle mirror --as-of 2025-12-31T23:00Z --backtest 2023-01-01
.venv/bin/candle mirror --as-of 2026-11-30T23:00Z --backtest 2026-01-01
```

In 2023–2025, the relative reduction in mean absolute price error was 0.53%
at 1 hour, 0.47% at 4 hours and 0.44% at 24 hours. Error increased by 0.07% at
7 days and 0.20% at 30 days. The table below shows the subsequent January–November
2026 replay. Earlier Candle research had already reported aggregate results
for this period. Forward results remain unknown.

| Window | Scored | Mirror MAE | Unchanged MAE | Relative gain (95% interval) | In 80% range | Direction correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 hour | 8,015 | 0.2990% | 0.2993% | +0.11% (−0.07% to +0.27%) | 79.7% | 52.1% |
| 4 hours | 2,003 | 0.6035% | 0.6046% | +0.18% (−0.20% to +0.51%) | 78.6% | 53.6% |
| 24 hours | 333 | 1.6065% | 1.6032% | −0.21% (−0.75% to +0.29%) | 80.5% | 46.2% |
| 7 days | 47 | 4.7025% | 4.7044% | +0.04% (−0.75% to +0.80%) | 80.9% | 55.3% |
| 30 days | 11 | 11.7174% | 11.7081% | −0.08% (too few weeks) | 63.6% | 54.5% |

MAE averages the absolute price error divided by the starting close. The
unchanged forecast repeats that close. Gain equals one minus the ratio of the
two errors. Intervals use 2,000 paired resamples of UTC weeks, with at least
20 represented weeks required. All available intervals include zero. The
replay gives **no clear price accuracy advantage** over an unchanged price.
Direction excludes flat closes and awards half credit for even odds.
At 30 days, only 7 of 11 closes landed in the range. Treat that estimate
with particular caution. These tests measure forecast accuracy and cannot
establish trading profits.
