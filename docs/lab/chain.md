# Bitcoin network activity and exchange flows

**Excluded from point-in-time testing through 2025-12-31.** The local snapshot contains zero verified historical vintages. All six columns from [chain.py](../../src/candle/lab/chain.py) are missing on the supplied data. Omit them when fitting or scoring. This says nothing about predictive value.

## Coverage of the revised snapshot

The audit read `data/raw/onchain.parquet` with a Parquet predicate of `time <= 2025-12-31 00:00 UTC` on observation days. The 6,207 unique ordered UTC midnights from 2009-01-03 through 2025-12-31 match the full daily calendar. The six inputs have no negative or infinite values.

| Daily field | First valid day | Valid days | Leading nulls | Later gaps | Recorded zeros |
|---|---|---:|---:|---:|---:|
| TxCnt | 2009-01-03 | 6,207 | 0 | 0 | 258 |
| AdrActCnt | 2009-01-03 | 6,207 | 0 | 0 | 6 |
| FeeTotNtv | 2009-01-03 | 6,207 | 0 | 0 | 622 |
| SplyCur | 2009-01-03 | 6,207 | 0 | 0 | 6 |
| FlowInExNtv | 2011-04-24 | 5,366 | 841 | 0 | 13 |
| FlowOutExNtv | 2011-04-24 | 5,366 | 841 | 0 | 18 |

All six fields are positive on each of the 3,287 days from 2017-01-01 through the cutoff. Recorded zeros count as observations. No missing flow was interpreted as zero.

The [Coin Metrics Community daily BTC feed](https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?assets=btc&frequency=1d&metrics=TxCnt,AdrActCnt,FeeTotNtv,SplyCur,FlowInExNtv,FlowOutExNtv&start_time=2025-12-31&end_time=2025-12-31) supplies the fields. Candle's [adapter](../../src/candle/data/sources/coinmetrics.py) stores the day described. The [README](../../README.md) records the latest-revision policy. The cache metadata dates a fetch of the table as a whole. It cannot establish when each value or exchange address classification became known. A fixed delay alone leaves that risk unresolved. See [source credit and licensing](../public-audit.md).

## Admission rule for future data

An optional `onchain_first_seen` table requires an immutable original snapshot per UTC observation day D, indexed by D at midnight, with a timezone-aware UTC `seen_at` for that exact row. No such archive ships with the seed. Never attach inferred timestamps to revised values. Store missing fields as missing and preserve each original record when later corrections arrive.

The [existing two-day delay](../../src/candle/features/availability.py) sets a cutoff. A snapshot must have been observed between D + 24h and D + 48h inclusive. It feeds closes from D + 48h inclusive to D + 72h exclusive. Earlier partial observations, late deliveries, missing days and unknown receipt times leave holes. A missing input breaks each calendar window that needs it. No stale value carries into the next day.

* Transaction and active-address growth each compare the logarithms of adjacent seven-day sums. Active addresses may repeat across days.
* Weekly fee intensity divides total BTC fees by total transactions.
* One-day and seven-day net exchange flows divide BTC inflows less outflows by current supply at the window end.
* Weekly exchange imbalance divides net flows by gross flows. A positive value means net movement into tagged exchanges. It cannot establish who transferred funds or whether a sale occurred.

Zero denominators and undefined logarithms yield missing values. Tests use synthetic observations only.
