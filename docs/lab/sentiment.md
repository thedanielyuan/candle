# Sentiment, news and search interest through 31 December 2025

**Only Fear & Greed has a usable release schedule under the existing source
assumptions.** The seed contains no per-row receipt log for either daily
series. If the analysis requires independently verified first receipts,
exclude the whole family. No news or search signal was reconstructed.

## Offline coverage

The audit filtered both Parquet files in `data/raw` on
`time <= 2025-12-31 00:00 UTC`. All rows had distinct ordered midnight UTC
stamps and finite values.

| Source | First day | Observations / calendar days | 2023–2025 | Range |
| --- | --- | ---: | ---: | ---: |
| [Alternative.me Crypto Fear & Greed](https://alternative.me/crypto/fear-and-greed-index/) | 2018-02-01 | 2,887 / 2,891 | 1,095 / 1,096 | 5–95 |
| [Wikimedia Bitcoin pageviews](../../src/candle/data/sources/wikimedia.py) | 2015-07-01 | 3,837 / 3,837 | 1,096 / 1,096 | 2,880–344,686 |

Fear & Greed lacks 14–16 April 2018 and 26 October 2024. The
[adapter](../../src/candle/data/sources/alternative.py) assumes each daily
index value is published shortly after midnight and fixed thereafter. The
[lab](../../src/candle/lab/sentiment.py) follows Candle's
[one-hour delay](../../src/candle/features/availability.py) and expires each
value at 01:00 UTC the next day. This assumes timely historical publication.
Any late delivery or correction would undermine that assumption.

| Feature | Meaning | Available hourly closes out of 26,304 in 2023–2025 |
| --- | --- | ---: |
| `sent_fng` | Index divided by 100 | 26,280 |
| `sent_fng_chg_1d` | Change in scaled index over one day | 26,256 |
| `sent_fng_chg_7d` | Sum of seven consecutive daily changes | 26,112 |
| `sent_wiki_dev_7d` | Log pageviews minus median log pageviews over the prior seven days | 0 |

Every required day must be present. Exclude the empty column before selecting
complete rows. Hourly repeats represent the same daily release.

## Missing histories

* English Wikipedia's daily user pageviews measure attention. They cannot
  identify searches or sentiment. The cached `wiki` table lacks original
  vintages. Future `wiki_first_seen` archives must preserve the first
  completed count per midnight D, with positive finite `views` and UTC
  `seen_at` between D + 24h and D + 48h inclusive. The value enters at
  D + 48h and expires at D + 72h.
* The [RSS cache](../../src/candle/news.py) keeps up to 12 recent headlines
  for display. Publication dates alone cannot reconstruct first receipt,
  edits, duplicate removal or feed outages. Historical news counts and tone
  remain unavailable. Preserve original stories, receipt times and feed
  polling status before testing them.
* There is no local keyword search history or Google Trends archive.
  Preserve each query's geography, time range, scaling and first response
  time before comparing observations. Avoid normalizing past interest with
  a future peak.
