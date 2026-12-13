# Stablecoin liquidity

**Exclude these five columns from strict historical testing.** The supplied cache
has zero verified first observations. [The lab](../../src/candle/lab/stable.py)
returns missing values for all 73,411 hourly closes from 17 August 2017 05:00
through 31 December 2025 23:00 UTC. Omit the columns before filtering rows.

## Coverage through 31 December 2025

The audit filtered `data/raw/stablecoins.parquet` on
`time <= 2025-12-31 00:00 UTC`. All 2,955 calendar dates from 29 November 2017
through the cutoff have one finite positive value at midnight UTC. There were
no duplicate, missing or off-grid observations within that span. All 1,096
development dates in 2023–2025 have values.

The aggregate was unchanged from the previous day 288 times, all in 2017–2018.
It stayed at $60,183,528 for 132 consecutive dates from 29 January through
9 June 2018. On 11 January 2018 the series jumped from $110,105 to $30,146,817.
These patterns warrant checking asset coverage before interpreting changes.
The series alone cannot identify liquidity available for BTC purchases.

## Timing and revisions

The [DefiLlama adapter](../../src/candle/data/sources/defillama.py) reads
`totalCirculatingUSD.peggedUSD` from the
[all-chain chart](https://stablecoins.llama.fi/stablecoincharts/all) as
`total_usd`. A day stamp describes the observation period. The newest day can
still change. [Cache updates](../../src/candle/data/validate.py) replace
historical values, and file-level fetch metadata cannot recover what observers
saw at a past close. The [ordinary one-day lag](../../src/candle/features/availability.py)
cannot resolve revisions.

Future use requires a separate immutable `stablecoins_first_seen` table with
one row per UTC midnight D, positive finite `total_usd` and UTC `seen_at` for
the first receipt of that completed day's total. Preserve originals on correction.
Do not reconstruct timestamps from the current cache. Allow a full day after
day-end for collection. A receipt between D + 24h and D + 48h inclusive can
enter closes from D + 48h inclusive until D + 72h exclusive. Missing, early,
late or undated receipts break every window containing that day.

| Column | Definition |
| --- | --- |
| `stable_growth_1d`, `stable_growth_7d`, `stable_growth_30d` | Sum of consecutive daily log changes over the indicated period |
| `stable_acceleration_7d` | Last seven days of log growth minus the preceding seven days |
| `stable_expansion_share_7d` | Fraction of seven daily changes strictly above zero |

The longest window needs 31 consecutive eligible daily totals. Repeating the
same observation across hourly closes adds no independent releases.
