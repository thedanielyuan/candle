# Tide v1 · Bitcoin and crypto market forecasts

**What worked best was identifying unusually volatile hours.** From 1 January to 13 December 2026, 178 of 253 Bitcoin warnings for a move of at least 1% either way were correct. That is 70.36% of warnings. There were 901 such moves in total, so **723 went unflagged**. Knowing which direction would hit was considerably harder. Only 33.18% of upside warnings and 30.30% of downside warnings hit.

**Every correct joint warning came after recent volatility.** In 84 cases Bitcoin crossed a 1% hourly barrier after a full day without such a move. Tide issued no joint warning for any of those hours. It also missed all 93 equivalent basket events. A quiet forecast can precede a large move.

**The data does not establish reliable price timing.** Bitcoin closed on the predicted side of its starting level 52.13% of the time at one hour. Average absolute price error was 220.87 USDT, against 221.01 for an unchanged price. A difference of 0.14 USDT provides little practical advantage. The basket's one-hour directional accuracy was 51.08%. These results measure forecasts. They say nothing about returns after spreads, fees, latency or slippage.

[Evaluation plan](TIDE_PROTOCOL.md) · [Unrounded scores](evidence/tide-v1/evaluation.json) · [Every forecast and outcome](evidence/tide-v1/predictions.parquet) · [Independent audit](scripts/audit_tide.py)

Open the [offline evidence viewer](reports/tide-evidence.html) to compare predicted probabilities with observed frequencies, inspect a specific UTC window, filter false warnings and missed moves, or export selected rows to CSV. To build the viewer from the included evidence, run `.venv/bin/python scripts/inspect_tide.py`. This needs neither market downloads nor training.

## Use it locally

From the project directory, use Python 3.12 or newer and the checked-in uv lockfile. No exchange account, token, model download, cloud inference or paid service is required. The first update may take several minutes. A cached run reads all model data from disk.

```sh
uv sync --locked
.venv/bin/candle update --source btc_1h --source tide
.venv/bin/candle backtest --fresh
.venv/bin/python scripts/audit_tide.py
.venv/bin/candle dashboard --watch --open
```

Use a single watcher per project home. The watcher begins refreshing 30 seconds after each UTC hour and checks the contextual feeds every 10 minutes. A failure retries after two minutes. Ctrl+C stops a foreground watcher. The Mac launcher **Candle Dashboard.command** starts the same command. A standalone browser tab can update a live trade quote without retraining or moving the forecast's reference price.

If the watcher is already running, open the [local dashboard](reports/site/index.html) with `?watch=1` after the filename for automatic page refresh. The plain file shows the saved forecast. The **Market** tab gives Tide's BTC/USDT thresholds and its basket risks. Personal browser alerts can suggest the same numbers but monitor USD trades on other exchanges and can remain active past the model deadline. Opening the dashboard or setting a personal alert does not place an order.

| Command | Result |
| --- | --- |
| `candle dashboard` | Issue once, render [the local dashboard](reports/site/index.html) and [the saved report](reports/latest.html). |
| `candle forecast --no-update --json` | Issue using the local cache. Fails if the latest required close is missing. An on-time issue can enter the live log. |
| `candle hourly --diagnostics --json` | Read-only forecast, prospective scores and full historical evaluation. No network calls, new snapshots or backfilling. |
| `candle backtest --json` | Read or rebuild the fixed test, returning unrounded scores, baselines, sample sizes and intervals. |
| `candle report` | Render the saved issue again, without fitting. |
| `candle status` | Inspect local data and forecast status. |
| `candle intelligence --evaluate` | Group existing BTC scores from the latest on-time fit by available context. This cannot demonstrate the benefit of adding an input. |

The **Forecast** tab shows BTC at 1h, 4h and 24h. The lower and upper markers are the 10th and 90th percentiles of the closing price. The price can move through either marker and return before the deadline. The central value is the median. The **Market** tab shows both targets and the earlier ±2% deadlines. **Track record** separates historical testing from on-time forecasts. The time on the exchange quote can be later than the start of the forecast.

In JSON, `outlook.horizons` contains short BTC windows, `horizons` contains BTC at 1, 7 and 30 days, and `market_outlook.horizons` contains all five basket durations. The 24h BTC forecast is identical in both views. Probabilities and changes are fractions. Use `origin`, `issued_at` and `target_time` to check how much of a window has elapsed. A warning can arrive after a level was reached. The dashboard’s user-set price alerts are separate from these statistical estimates.

## What counts as a pump or dump

Tide forecasts **BTC/USDT on Binance**. USDT can diverge from USD. The market proxy is an equal-weight basket of ETH, BNB, XRP, ADA, SOL, DOGE, LTC and LINK, also against USDT. Each forecast resets the basket to 100 and rebalances the eight components equally at each hourly close. For example, 102 means a 2% increase. This is a selected set of surviving, liquid assets. It excludes Bitcoin and does not represent the whole crypto market.

| Window | Pump | Dump | When measured |
| --- | ---: | ---: | --- |
| 1 hour | +1% | −1% | Through the next hourly close |
| 4 hours | +2% | −2% | By hours 1, 2 and 4, all relative to the same starting close |
| 24 hours | +5% | −5% | Through the following day's same-hour close |

Bitcoin uses the high and low of every subsequent completed bar. The basket uses synchronized hourly closes. Combining highs or lows from different minutes would imply an unobserved basket value. The basket can therefore miss an excursion that reverses within an hour. Reaching the level counts. A window can hit **both** sides. The joint event counts that window once. Longer 7d and 30d forecasts also include exploratory 10% and 20% barriers in JSON.

A side warning starts at a forecast probability of 20%. The joint warning requires at least 50% probability of either barrier. A directional call requires 60% on one side at 1h or 4h. Other windows still receive a full distribution. A 20% risk warning may be useful for attention while being wrong most of the time. It is not a prediction that the move is more likely than staying inside the boundary.

## What was tested

The [protocol and code hashes](TIDE_PROTOCOL.md) were recorded locally before the first Tide evaluation on the holdout. These records have no independent timestamp. The previous project had published aggregate BTC statistics covering part of this period. This is a historical holdout for the new model, with a separate prospective log for genuinely new issues.

* Model development used only earlier data. Expanding validation splits in 2024 and 2025 were used to compare specifications. Those splits informed the design and are excluded from the numbers below.
* Training begins with raw hourly bars from 1 October 2020. The first eligible origin depends on feature history. The ten fits used 37,084 to 43,256 eligible, overlapping training examples. The latest **outcome** in any fit was 31 December 2025 at 23:00 UTC. All scalers, coefficients, empirical paths and training base rates use only those observations.
* The first test origin was 1 January 2026 at 00:00 UTC. Deadlines include 13 December 2026 at 00:00 UTC. All test forecasts use identical fitted parameters. Completed observations up to each origin update the current state. No future outcome updates the parameters, thresholds or calibration.
* Each asset and horizon starts at the first origin and advances by one full horizon. Four-hour forecasts start at 00, 04, 08, 12, 16 and 20 UTC. Daily forecasts start at midnight. No windows overlap within a given series. The markets and horizons share outcomes, so the total of **21,572 rows, zero skipped**, is not an independent sample size.
* Approximate 95% intervals use 2,000 paired draws of calendar blocks of at least one week or two horizons, whichever is longer. Thin or degenerate samples have no interval. These are individual comparisons without correction for testing several metrics. There are only 49 weekly and 11 monthly observations per target.

### Closing price and direction

Direction scores every window, including those without a call. A flat close counts as non-up. An exact 50% probability receives half credit. Always up is the fraction that closed strictly higher. MAE is the mean absolute error of the median, measured in USDT for BTC and points per 100 for the basket. Flat MAE uses the starting price. MAPE divides each absolute error by its realized close. The final column is observed coverage of the nominal 80% range.

| Window | Tests | Correct | 95% interval | Always up | MAE | Flat MAE | MAPE | 80% held |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BTC 1h | 8,304 | 52.13% | 51.24% to 53.00% | 49.35% | 220.87 | 221.01 | 0.31% | 77.19% |
| BTC 4h | 2,076 | 52.26% | 50.14% to 54.34% | 49.71% | 449.28 | 450.13 | 0.64% | 77.22% |
| BTC 24h | 346 | 51.45% | 46.86% to 56.29% | 48.27% | 1,207.48 | 1,206.98 | 1.72% | 76.88% |
| BTC 7d | 49 | 42.86% | 28.57% to 56.25% | 40.82% | 3,594.24 | 3,586.77 | 5.05% | 81.63% |
| BTC 30d | 11 | 45.45% | — | 45.45% | 8,822.99 | 8,784.98 | 12.94% | 63.64% |
| Basket 1h | 8,304 | 51.08% | 50.04% to 52.15% | 49.69% | 0.3980 | 0.3971 | 0.40% | 79.54% |
| Basket 4h | 2,076 | 50.67% | 48.71% to 52.62% | 49.42% | 0.8177 | 0.8166 | 0.82% | 77.07% |
| Basket 24h | 346 | 49.71% | 44.57% to 55.20% | 48.27% | 2.1036 | 2.1085 | 2.12% | 80.35% |
| Basket 7d | 49 | 44.90% | 31.91% to 58.00% | 46.94% | 5.6066 | 5.5990 | 5.84% | 77.55% |
| Basket 30d | 11 | 36.36% | — | 36.36% | 13.6694 | 13.6233 | 15.13% | 72.73% |

At 1h, BTC direction beat always-up by 2.78 percentage points with a paired 95% interval of +1.53 to +4.03 points. At 4h the gain was 2.55 points, with a paired interval of +0.05 to +5.15. The 24h interval crossed zero. One-hour BTC direction probability error was 0.25012 on the Brier scale, slightly worse than 0.25000 for even odds. A slight advantage in choosing a side does not establish precise probabilities. All available paired intervals for improvement in median price error include zero.

Always predicting a flat or lower close scored 50.65%, 50.29% and 51.73% on BTC at 1h, 4h and 24h. It outperformed Tide at 24h. Across the ten market and duration combinations, only 4h BTC had lower directional Brier error than even odds, at 0.249756. This is a reduction of about 0.10%.

### Calls at 60% or above

The call rule was fixed before evaluation. The mean probabilities were checked afterwards using the [reliability tables](evidence/tide-v1/reliability.json). They show overconfidence, especially for the basket. The four-hour BTC result comes from a small, schedule-dependent subset.

| Window | Calls / tests | Correct | Mean predicted | Hit rate | 95% interval | Share called |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BTC 1h | 566 / 8,304 | 303 | 62.18% | 53.53% | 49.34% to 57.75% | 6.82% |
| BTC 4h | 134 / 2,076 | 81 | 62.29% | 60.45% | 52.94% to 68.33% | 6.45% |
| Basket 1h | 341 / 8,304 | 173 | 61.81% | 50.73% | 46.28% to 55.25% | 4.11% |
| Basket 4h | 44 / 2,076 | 19 | 61.63% | 43.18% | 26.92% to 59.19% | 2.12% |

### Pump and dump warnings

Base rate is the event frequency in all test windows. Precision is the share of warnings that hit. Recall is the share of real events that were caught. False alerts are counts. Lower Brier error is better. The last column is the reduction in probability error versus using the frequency over the preceding 720 completed, hourly-spaced windows of the same length. A negative number favors that benchmark. The [full evaluation](evidence/tide-v1/evaluation.json) also reports performance against the pre-2026 training frequency, ROC AUC, average precision, false-positive rates and available confidence intervals.

| Window | Event | Base rate | Hits / alerts | Precision | Recall | False alerts | Brier | vs 30d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BTC 1h | pump | 5.32% | 140 / 422 | 33.18% | 31.67% | 282 | 0.04390 | 11.23% |
| BTC 1h | dump | 5.86% | 133 / 439 | 30.30% | 27.31% | 306 | 0.04955 | 8.41% |
| BTC 1h | either | 10.85% | 178 / 253 | 70.36% | 19.76% | 75 | 0.07547 | 18.85% |
| BTC 4h | pump | 5.39% | 31 / 93 | 33.33% | 27.68% | 62 | 0.04631 | 8.07% |
| BTC 4h | dump | 5.97% | 31 / 104 | 29.81% | 25.00% | 73 | 0.05171 | 5.61% |
| BTC 4h | either | 11.18% | 39 / 54 | 72.22% | 16.81% | 15 | 0.08203 | 13.64% |
| BTC 24h | pump | 5.78% | 4 / 10 | 40.00% | 20.00% | 6 | 0.04904 | 10.41% |
| BTC 24h | dump | 5.49% | 2 / 12 | 16.67% | 10.53% | 10 | 0.05154 | -0.31% |
| BTC 24h | either | 11.27% | 4 / 7 | 57.14% | 10.26% | 3 | 0.08799 | 10.06% |
| Basket 1h | pump | 3.89% | 25 / 93 | 26.88% | 7.74% | 68 | 0.03570 | 4.46% |
| Basket 1h | dump | 3.99% | 17 / 73 | 23.29% | 5.14% | 56 | 0.03658 | 4.13% |
| Basket 1h | either | 7.88% | 14 / 24 | 58.33% | 2.14% | 10 | 0.06559 | 9.08% |
| Basket 4h | pump | 5.15% | 9 / 32 | 28.13% | 8.41% | 23 | 0.04644 | 5.25% |
| Basket 4h | dump | 5.83% | 9 / 42 | 21.43% | 7.44% | 33 | 0.05260 | 3.64% |
| Basket 4h | either | 10.89% | 11 / 14 | 78.57% | 4.87% | 3 | 0.08760 | 8.83% |
| Basket 24h | pump | 6.36% | 2 / 10 | 20.00% | 9.09% | 8 | 0.05957 | 0.28% |
| Basket 24h | dump | 6.94% | 2 / 15 | 13.33% | 8.33% | 13 | 0.06552 | 1.79% |
| Basket 24h | either | 13.29% | 2 / 4 | 50.00% | 4.35% | 2 | 0.11657 | 1.53% |

At one hour the 95% interval for BTC joint warning precision was 60.00% to 74.44%, with recall between 7.44% and 32.86%. Many warnings occur close together during turbulent weeks. Basket joint warnings were especially sparse. A 78.57% hit rate on just 14 basket warnings at 4h is highly uncertain.

### Timing inside four hours

These are cumulative results from the **same 2,076 windows per market**. Each cell shows actual event count and mean forecast probability by the deadline. The two-hour column includes hits from the first hour. An event by one hour here requires 2%, unlike the standalone 1h forecast.

| Market | Side | By 1h | By 2h | By 4h |
| --- | ---: | ---: | ---: | ---: |
| BTC | pump | 18 / 0.79% | 50 / 2.12% | 112 / 5.09% |
| BTC | dump | 12 / 0.87% | 42 / 2.28% | 124 / 5.44% |
| BTC | either | 30 / 1.65% | 91 / 4.36% | 232 / 10.34% |
| Basket | pump | 12 / 0.40% | 37 / 1.30% | 107 / 3.82% |
| Basket | dump | 13 / 0.63% | 38 / 1.91% | 121 / 5.17% |
| Basket | either | 25 / 1.03% | 74 / 3.20% | 226 / 8.97% |

## Additional checks after the primary test

### Did the warning identify the right side?

**All 253 Bitcoin one-hour joint warnings also raised both side warnings.** Both probabilities can be high because the model expects volatility. In the 42 hours with only an upside warning, 8 hit the upside and 16 the downside. In the 59 hours with only a downside warning, 11 hit the downside and 12 the upside. Those outcomes provide little support for acting on a single side.

The [warning counts](evidence/tide-v1/reliability.json) separate the two 20% side thresholds from the 50% joint threshold. The last column compares which side Tide rated as more likely with the side that hit, among **all** windows that later touched exactly one level. That subset cannot be known at forecast time. It excludes both quiet windows and those hitting both levels. It is a different question from predicting where the period closes.

| Window | Pump warning only | Dump warning only | Both warnings | Both among joint warnings | Higher-risk side right on single touches |
| --- | ---: | ---: | ---: | ---: | ---: |
| BTC 1h | 42 | 59 | 380 | 253 / 253 | 395 / 873 (45.25%) |
| BTC 4h | 5 | 16 | 88 | 54 / 54 | 109 / 228 (47.81%) |
| BTC 24h | 1 | 3 | 9 | 7 / 7 | 16 / 39 (41.03%) |
| Basket 1h | 41 | 21 | 52 | 22 / 24 | 323 / 654 (49.39%) |
| Basket 4h | 3 | 13 | 29 | 14 / 14 | 120 / 224 (53.57%) |
| Basket 24h | 0 | 5 | 10 | 4 / 4 | 24 / 46 (52.17%) |

### How much time was there?

An [independent one-minute reconstruction](scripts/tide_latency.py) checked 498,240 public Binance BTC/USDT minutes. All nine aggregated bar fields matched across 8,304 hours. All 10,726 BTC short windows matched the saved outcomes, including the earlier 4h checkpoints. [The timing evidence](evidence/tide-v1/latency.json) includes archive hashes and the digest of the normalized minutes.

Counts below are cumulative among correct alerts. Minute zero starts at the scheduled close. The median is the opening minute of the first touching bar, measured from that close. The last column gives no credit to hits in the first five minutes and keeps **all warnings** in the denominator. It is a sensitivity check. Actual delivery times and execution prices are unknown.

| BTC window | Hits / alerts | First minute | First 5 min | First 15 min | Median min | Hit after ≥5 min / alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1h pump | 140 / 422 | 3 | 12 | 45 | 23 | 128 / 422 (30.33%) |
| 1h dump | 133 / 439 | 0 | 7 | 37 | 22 | 126 / 439 (28.70%) |
| 1h either | 178 / 253 | 3 | 18 | 68 | 20 | 160 / 253 (63.24%) |
| 4h pump | 31 / 93 | 0 | 0 | 1 | 111 | 31 / 93 (33.33%) |
| 4h dump | 31 / 104 | 0 | 0 | 4 | 160 | 31 / 104 (29.81%) |
| 4h either | 39 / 54 | 0 | 0 | 5 | 118 | 39 / 54 (72.22%) |
| 24h pump | 4 / 10 | 0 | 0 | 0 | 610 | 4 / 10 (40.00%) |
| 24h dump | 2 / 12 | 0 | 0 | 0 | 498.5 | 2 / 12 (16.67%) |
| 24h either | 4 / 7 | 0 | 0 | 0 | 516.5 | 4 / 7 (57.14%) |

### How stable were the results?

**Recent volatility.** For each horizon, look at the individual windows in the previous 24 hours. Call the period quiet if none reached either barrier. A quiet day by this definition can include a gradual price change larger than the threshold. Count incomplete lookbacks separately. These groups use only prior information available at the close. The [monthly and lookback counts](evidence/tide-v1/reliability.json) also include separate upside and downside results.

| Window | After quiet day | Joint alerts | Events caught | Events caught after a recent move | Incomplete lookback |
| --- | ---: | ---: | ---: | ---: | ---: |
| BTC 1h | 2,321 | 0 | 0 / 84 | 178 / 817 | 24 |
| BTC 4h | 1,224 | 1 | 0 / 72 | 39 / 160 | 6 |
| BTC 24h | 306 | 2 | 0 / 27 | 4 / 12 | 1 |
| Basket 1h | 2,440 | 0 | 0 / 93 | 14 / 561 | 24 |
| Basket 4h | 1,200 | 1 | 0 / 84 | 11 / 142 | 6 |
| Basket 24h | 299 | 1 | 0 / 37 | 2 / 9 | 1 |

Bitcoin one-hour joint warnings were concentrated in February and the first twelve days of December. Together those periods accounted for 176 of the 253 warnings. April, July and October had no joint warnings despite 119 qualifying moves between them. The [viewer](reports/tide-evidence.html) shows each month and lets you select windows after a quiet day.

**Start-time sensitivity.** Repeating the original fit at every possible start offset reproduced all six primary hourly schedules. Pooling all origins resembles how the live hourly stream is scheduled. Those windows overlap, so the pooled rates below carry no independent confidence intervals. BTC four-hour calls fell from 81/134 correct on the original grid to 276/517 across all starts. [See every offset.](evidence/tide-v1/phases.json)

| Window | Direction across starts | Pooled direction | Hits / either alerts | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| BTC 4h | 50.02% to 52.26% | 51.37% | 169 / 223 | 75.78% | 18.11% |
| BTC 24h | 46.38% to 53.33% | 50.62% | 68 / 108 | 62.96% | 7.26% |
| Basket 4h | 50.67% to 51.47% | 51.02% | 43 / 57 | 75.44% | 4.65% |
| Basket 24h | 48.41% to 55.36% | 51.91% | 54 / 95 | 56.84% | 4.65% |

**Range quality.** Compare the 80% closing interval against the 10th and 90th percentiles of the previous 720 fully observed returns of the same duration. The Winkler score adds the range width to ten times the distance of an outside close from the nearest edge. This penalizes both unnecessarily wide ranges and large misses. Lower scores are better. All rows matched. Approximate paired intervals use 12 contiguous 30-day blocks, including one partial block. [See interval widths, coverage and matched scores.](evidence/tide-v1/ranges.json)

| Window | Tide score | 30d score | Improvement | 95% interval | 30d coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| BTC 1h | 1,102.97 | 1,222.07 | 9.75% | 7.80% to 11.63% | 78.48% |
| BTC 4h | 2,243.79 | 2,438.53 | 7.99% | 6.20% to 9.88% | 79.34% |
| BTC 24h | 6,204.73 | 6,643.37 | 6.60% | 1.55% to 10.64% | 78.61% |
| Basket 1h | 1.983 | 2.160 | 8.19% | 6.47% to 9.92% | 79.18% |
| Basket 4h | 4.059 | 4.352 | 6.73% | 5.18% to 8.42% | 79.19% |
| Basket 24h | 10.673 | 11.354 | 5.99% | 0.99% to 10.23% | 79.48% |

Tide reduced average interval penalties while under-covering BTC. The nominal 80% level should be read alongside the observed 77% coverage. No supplemental check changed the model or alert rules.

## Model and data

[Features](src/candle/tide/frame.py) use completed hourly returns, high–low ranges, volume, trade counts, taker pressure, distance to volume-weighted price, breadth, dispersion, and relative BTC/basket performance. Session and weekly features use clock information and prior weeks. The slow forecasts use rotation of the basket against BTC. The feature grid preserves gaps. Any missing bar along a realized path invalidates that window.

[The model](src/candle/tide/law.py) fits one conditional distribution for each asset and duration. A regularized signed projection estimates the tendency to finish higher. A second projection estimates the log size of the high–low excursion. Historical paths are indexed by closing side and expressed in units of their own fitted size. At prediction time the current size and sign masses rescale the reference paths. Quantiles, upper and lower touch probabilities, and the chance of hitting either side all follow from those paths. Combining the two extremes before sorting keeps joint events consistent. Shorter checkpoints use prefixes of those same paths.

Only public spot candles feed the model. The basket loader uses [Binance public data files](https://github.com/binance/binance-public-data) and [public spot klines](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/rest-api/market). BTC uses the project's keyless Binance hourly source. The model rejects a substitute exchange, incomplete latest hour or missing basket constituent. Other market series, live tickers and headlines are displayed for context. They cannot change these forecasts.

The production commands use `tide_v1`. Previous competitions, ensemble state, blended forecasts and old ledgers remain separate for historical reproduction. Mirror remains independent. The local changes do not update the hosted site.

## Reproducibility and live evidence

The [replay](src/candle/tide/replay.py) physically truncates training bars and joins realized outcomes only after forecasting. The [independent verifier](scripts/audit_tide.py) rebuilds price paths from raw bars and checks the split, scores and hashes without importing a Candle forecaster. It does not establish when a file was created or verify bootstrap limits. Run these checks after the initial update and backtest.

```sh
.venv/bin/python scripts/audit_tide.py
.venv/bin/python scripts/audit_tide.py --artifacts evidence/tide-v1
.venv/bin/python scripts/tide_phases.py
.venv/bin/python scripts/tide_reliability.py
.venv/bin/python scripts/tide_ranges.py
.venv/bin/python scripts/inspect_tide.py
.venv/bin/python -m pytest -m "not network" tests/test_tide*.py tests/test_audit_tide*.py
```

The optional lead-time check uses an additional 25 MB of public one-minute data. Run `.venv/bin/python scripts/tide_latency.py --download` once, then omit `--download` to repeat it offline. The model never reads these files.

The [local fit](artifacts/tide/fit.npz) contains numeric parameters and empirical path arrays. Loading it never requires pickle. The [release check](tests/test_tide_release.py) compares every forecast field against the saved replay with refitting disabled. The initial parameter SHA-256 is `1d0a4a70f70154f5d0c81ab26def028b11b0da35c721926da28acd2ba51abee8`. The original predictions digest is `d06e0e995aab3affd0d6920d23072775d70aca2bc2dd37f60e2820ead8a0a914`. Exchange revisions or numerical libraries can change a rebuild. The evidence directory preserves the original run separately from the working cache.

A second release check takes 13 individual hours, including the first, middle and last origins of each grid and the US and UK clock changes. It removes every later candle before calling the live forecaster. All 68 applicable forecasts matched the original batch replay, including the calls, risk warnings and earlier two-percent checkpoints. The numerical tolerance was `1e-12` relative or `1e-14` absolute.

A separate empty `CANDLE_HOME` on the same computer was populated using only `candle update --source btc_1h --source tide`. Without any optional model packages, the new download reproduced the fitted parameter hash, byte-identical historical evaluation and prediction files and identical BTC and basket forecasts for 13 December at 18:00 UTC. The raw-path audit verified all 21,572 rows again.

The [release check](src/candle/tide/release.py) compares six digests after forecasting. They cover the model, scoring code, training data, evaluation data, fitted parameters and canonical test rows. The JSON field `release.matches` records agreement. A changed rebuild displays a notice and `release.different` lists the differences. The historical numbers displayed for that rebuild come from its own evaluation.

[Live recording](src/candle/tide/forward.py) accepts the first issue from the close through five minutes after it. Late refreshes can produce a snapshot but cannot backfill the log. BTC and all eight component anchors are checked at scoring time. Revisions or missing paths are counted separately. Results from a different fit are excluded. Only fully elapsed windows are scored. The [local ledger](artifacts/tide.jsonl) stores the time and probabilities actually issued. A few live observations cannot establish accuracy.

After the first on-time forecast, run `.venv/bin/python scripts/audit_tide_live.py` to [independently verify](scripts/audit_tide_live.py) the local record and the scores in the latest snapshot against raw bars. This checks the fit, starting prices, issue times and matured outcomes. An exact basket interval endpoint can differ by floating-point rounding when recomputed. The verifier flags discrepancies. These local records have no outside timestamp witness.

The [initial prospective check](evidence/tide-v1/forward-plan.md) has a fixed end time. The recorded time marks local issuance, before optional context refresh, HTML rendering and any browser reload. It cannot prove when someone saw an alert.
