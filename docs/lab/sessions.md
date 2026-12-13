# Hourly BTC session clocks and coverage

## Timestamp convention

At forecast origin T, the latest complete spot bar opened at T − 1 hour. The
ten float columns in [sessions.py](../../src/candle/lab/sessions.py) use only T.
They remain defined across gaps. A clock value alone cannot establish that a
trade occurred or a price is available.

- `sess_hour_sin` and `sess_hour_cos` encode the UTC hour on a 24-hour circle.
  `sess_week_sin` and `sess_week_cos` encode hours since Monday 00:00 UTC on a
  168-hour circle. `sess_weekend` flags Saturday and Sunday UTC.
- `sess_tokyo`, `sess_london` and `sess_new_york` measure the fraction of
  [T, T + 1 hour) inside local weekday windows of 09:00–17:00, 08:00–16:30
  and 09:30–16:00 respectively. These windows approximate business activity
  and ignore holidays, lunch breaks and early closures. Local time conversion
  handles daylight saving independently. For example, the New York value is
  0.5 at 13:00 UTC on Monday 17 March 2025.
- `sess_funding_now` and `sess_funding_next` flag nominal 00:00, 08:00 and
  16:00 UTC boundaries at T and T + 1 hour respectively. The first scheduled
  boundary is 10 September 2019 08:00 UTC per the
  [Binance adapter](../../src/candle/data/sources/binance.py). Neither flag
  reads a funding rate or confirms a settlement.

## Raw spot audit through 31 December 2025 23:00 UTC

The audit filtered `data/raw/btc_1h.parquet` on open timestamp
`time < 2025-12-31 23:00 UTC`, added one hour to get close times and compared
them with the inclusive hourly grid from 17 August 2017 05:00 UTC through the
cutoff. The file covers **73,283 of 73,411 hours (99.826%)**. Observed rows
were ordered, unique and on the hour, with finite values in all nine fields.

There were **128 missing hours in 28 runs**. The longest run covered 33 closes
from 8 February 2018 02:00 through 9 February 2018 10:00 UTC. The last missing
close was 24 March 2023 14:00 UTC. The annual missing counts were 6 in 2017,
62 in 2018, 28 in 2019, 18 in 2020, 13 in 2021 and 1 in 2023. The grids for
2022, 2024 and 2025 were complete.

Four recorded bars had zero trades, zero volume and equal highs and lows.
Their UTC closes were 2017-09-06 17:00, 2019-06-07 22:00, 2021-02-11 04:00
and 2023-03-24 13:00. Excluding these leaves 73,279 positive-volume bars.

| Clock active at close | Expected hours | Missing bars | Zero-volume bars |
| --- | ---: | ---: | ---: |
| UTC weekend | 20,976 | 10 | 0 |
| Tokyo | 17,475 | 59 | 1 |
| London | 19,665 | 48 | 1 |
| New York | 15,295 | 20 | 2 |
| Funding boundary | 6,914 | 4 | 0 |
| One hour before funding | 6,915 | 4 | 0 |

Each row counts grid hours with a positive feature value, including half-hour
overlaps. Windows can overlap, so counts cannot be added across rows. The
last grid hour precedes a midnight boundary. Its scheduled flag requires no
subsequent observation.
