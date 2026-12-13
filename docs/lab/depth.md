# BTC depth coverage through 31 December 2025

**No depth history in the local cache.** The offline adapter returns three float
columns of NaNs until a validated `data/raw/book_depth.parquet` exists. The
Coinbase top-20 BTC-USD snapshot in `candle.market_depth` has no local historical
receipt log. Executed taker flow cannot recover resting orders.

## Public archive audit

[Binance USD-M BTCUSDT bookDepth](https://data.binance.vision/?prefix=data/futures/um/daily/bookDepth/BTCUSDT/)
provides free daily futures snapshots. The corresponding
[spot listing](https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix=data/spot/daily/bookDepth/BTCUSDT/)
was empty. The first futures key is dated 2023-01-01. The table counts
[2023](https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix=data/futures/um/daily/bookDepth/BTCUSDT/BTCUSDT-bookDepth-2023),
[2024](https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix=data/futures/um/daily/bookDepth/BTCUSDT/BTCUSDT-bookDepth-2024)
and [2025](https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix=data/futures/um/daily/bookDepth/BTCUSDT/BTCUSDT-bookDepth-2025)
S3 keys grouped by UTC file date. Lag uses the later ZIP or CHECKSUM
LastModified relative to the end of that day.

| File year | Pairs / calendar days | Median lag (h) | Over 12 h late from day end | Eligible by cutoff, at most |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 363 / 365 | 214.69 | 222 | 141 |
| 2024 | 365 / 366 | 6.93 | 6 | 359 |
| 2025 | 365 / 365 | 7.09 | 0 | 364 |

Missing dates were 2023-02-08, 2023-02-09 and 2024-04-18. The earliest
eligible day was 2023-07-12. The 2025-12-31 file could only arrive after the
cutoff. The **864 eligible dates are an upper bound** before inspecting rows.
Only four dates were sampled with SHA-256 verification. The 2023-01-09 ZIP
held eight timestamps, all in the final hour. The 2024-12-31, 2025-05-17 and
[2025-12-30](https://data.binance.vision/data/futures/um/daily/bookDepth/BTCUSDT/BTCUSDT-bookDepth-2025-12-30.zip)
files had 2,880, 2,819 and 2,739 timestamps respectively, median spacing 30 s
and longest gaps 47, 173 and 213 s. No bulk download was performed.

## Offline adapter and timing

For each day call `archive_day(day, payload, checksum, available_at)` with the
ISO date, daily ZIP bytes, matching [checksum text](https://data.binance.vision/data/futures/um/daily/bookDepth/BTCUSDT/BTCUSDT-bookDepth-2025-12-30.zip.CHECKSUM)
and an aware timestamp for the later object modification or a later logged receipt.
Concatenate accepted rows in date order. UTC day start is the index and
`available_s` stores Unix seconds rounded up. Archive metadata is a historical
availability estimate. [Binance documents replacements](https://github.com/binance/binance-public-data#updates)
and current timestamps cannot prove original receipt. Preserve hashes and
receipt times for prospective collection.

Negative percentage bands are bids and positive bands are asks, following
the [archive field convention](https://huggingface.co/datasets/tmmycruise/autoresearch-crypto-data).
At each timestamp the adapter requires positive paired BTC depths and at
least as much depth within 5% as within 1%. It computes bid minus ask divided
by their sum at both widths and total BTC at 1%. It takes the median within
each hour, then the median across all 24 hours. A day with fewer than 60
usable snapshots in any hour fails validation. The threshold is half the
nominal sample count in the inspected full days.

A summary may enter only at noon UTC the next day, provided both files were
available by then. It expires at the next noon. Missing or late days remain
empty. This measures lagged liquidity on one futures venue. It cannot supply
contemporaneous spot depth, spreads or level-by-level book changes.
