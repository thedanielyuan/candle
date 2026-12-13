# Hourly Binance BTCUSDT spot flow

`candle.lab.flow.features(bars)` expects a continuous hourly UTC **close** index.
The caller shifts the raw opening timestamps forward one hour and inserts NaN
rows for missing hours. The function keeps the same index and uses data through
each close. A bar must have finite, consistent positive prices, positive volume
and taker buy volume between zero and total volume. Each rolling calculation
requires a complete window. No values are filled across outages.

## Definitions

Let V be BTC volume, B buyer-initiated BTC volume, D = B − (V − B) and R =
log(close / open). Each feature name below has the prefix `flow_`.

| Feature | Calculation |
| --- | --- |
| `imbalance_1h`, `imbalance_4h`, `imbalance_24h` | Sum of D divided by sum of V over the stated window |
| `persistence_6h` | Six-hour mean of sign(D), with ties counting as zero |
| `gross_24h` | Sum of absolute hourly D divided by total 24-hour volume |
| `absorption_1h` | D/V times the fraction of the high–low range between the close and the high for net buying, or the close and the low for net selling |
| `absorption_4h` | Mean of the last four hourly absorption values |
| `effort_1h` | D divided by the mean absolute D of the previous 24 hours |
| `excess_effort_1h` | Effort minus R divided by the mean absolute R of the previous 24 hours |

A zero range or scale leaves the affected feature missing. Positive absorption
indicates net buying with a close below the high. Negative absorption indicates
net selling with a close above the low. Hourly aggregates cannot identify trade
sequence, resting liquidity or the cause of a price move.

## Gap audit

The local `data/raw/btc_1h.parquet` snapshot covers 73,411 expected close hours
from 2017-08-17 05:00 through 2025-12-31 23:00 UTC inclusive. There were 73,283
distinct rows (99.83%), 128 missing hours in 28 runs (longest 33 hours), four
zero-volume rows and no out-of-bounds taker buy volumes. Missing hours by year
were 6 in 2017, 62 in 2018, 28 in 2019, 18 in 2020, 13 in 2021 and 1 in 2023.
The other years had no missing hours.

| Required history including the current hour | Usable closes | Coverage |
| --- | ---: | ---: |
| 1 hour | 73,279 | 99.82% |
| 4 hours | 73,189 | 99.70% |
| 6 hours | 73,129 | 99.62% |
| 24 hours | 72,589 | 98.88% |
| 25 hours (all nine features available) | 72,559 | 98.84% |

To reproduce the counts, filter on raw opening time before shifting.

```python
import pandas as pd
from candle.lab.flow import features

end = pd.Timestamp("2025-12-31 23:00", tz="UTC")
raw = pd.read_parquet("data/raw/btc_1h.parquet", filters=[("time", "<", end)])
raw.index += pd.Timedelta(hours=1)
grid = pd.date_range(raw.index.min(), end, freq="h")
bars = raw.reindex(grid)
missing = pd.Series(~grid.isin(raw.index), index=grid)
runs = missing.groupby((~missing).cumsum()).sum()
print(len(grid), len(raw), missing.sum(), (runs > 0).sum(), runs.max())
print((raw.volume == 0).sum(), (~raw.taker_buy_volume.between(0, raw.volume)).sum())
x = features(bars)
print(x.count(), len(x.dropna()))
```
