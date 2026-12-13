# Cross-asset closes

The [lab](../../src/candle/lab/macro.py) uses the S&P 500, Nasdaq Composite,
VIX and 10-year Treasury yield as observed market closes. It assumes those
prints were stable and available by 22:00 UTC on the session date, following
the [project rule](../../src/candle/features/availability.py). The
[Yahoo cache](../../src/candle/data/sources/yahoo.py) lacks receipt times
and correction histories. These four series are unsuitable if verified
first publication is required.

## Cache audit through 31 December 2025

Filtering `data/raw/macro.parquet` to dates through the cutoff yielded
4,029 distinct weekday rows at UTC midnight from 4 January 2010. All six
series span both endpoints. All populated values are positive and finite.
The 4,173 weekdays in this span include holidays. Weekday gaps count all
absences, including closures, without claiming a data outage. Each series
has a maximum of five calendar days between successive prints.

| Column | Observations | Absent weekdays | 2023–25 prints | Usable 2023–25 hourly closes |
| --- | ---: | ---: | ---: | ---: |
| `macro_spx_ret` | 4,024 | 149 | 752 | 26,304 |
| `macro_nasdaq_ret` | 4,024 | 149 | 752 | 26,304 |
| `macro_vix_ret` | 4,024 | 149 | 752 | 26,304 |
| `macro_us10y_bp` | 4,022 | 151 | 752 | 26,304 |
| `macro_dxy_ret` | 4,025 | 148 | 754 | 0 |
| `macro_gold_ret` | 4,024 | 149 | 755 | 0 |
| `macro_eth_ret_1h` | 0 | — | 0 | 0 |

The first four columns also cover all 73,411 hourly grid points from
17 August 2017 05:00 through 31 December 2025 23:00 UTC. Repeated hourly
values represent the same release. Each market uses its own successive
populated dates. Returns are log differences, except for the yield change
in basis points (percentage-point change × 100). A gap over four calendar
days breaks a return. Each release expires once older than 96 hours.

## Exclusions

[Yahoo futures histories can change](../../README.md). Cached DXY and gold
settlements are excluded even with a delay. Future use requires immutable
completed-session `macro_first_seen` records with a UTC `dxy_seen_at` or
`gold_seen_at` per instrument. Only receipts between 24 and 30 hours after
the session stamp, inclusive, qualify for release at hour 30.

There is no historical ETH feed. An optional `eth_1h` table would require
UTC open timestamps and positive finite closes for both preceding hours.
No ETH value is carried across a gap. Drop the three unavailable columns
before any complete-row filter. No release vintages for economic statistics
or other rate tenors are available.
