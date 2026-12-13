# What Candle can learn from free Bitcoin data

Research review · 13 December 2026 · BTCUSDT spot

**Start with the hourly bars already on disk.** Keep the seven-input logistic regression as the 1h reference. Check the 4h blend and 24h reversal on new closes before drawing conclusions about accuracy. For sharp moves, the UTC hour and weekend indicator reduced historical error at all three horizons without an extra data feed.

## Three different forecasts

- **Higher close.** In the [12 December replay](direction-results.md), the 24h sign-only logit reduced Brier error from 0.25132 to 0.25039. Even odds score exactly 0.25000 on every binary outcome. [Symmetric reversal](../src/candle/direction.py) scored 0.24916, with an uncertain lead over even odds. It estimates one smoothed probability that reversal gets the outcome right. Pooling reduces the number of estimates but assumes the same success rate after rises and falls. Check calibration separately for those two cases.
- **Sharp move.** From the completed close, count whether the next 1h, 4h or 24h high reaches +1%, +2% or +5% and, separately, whether the low reaches −1%, −2% or −5%. Both can occur. These are price thresholds with no inference about manipulation. Compare [separate logistic regressions](../src/candle/move_watch.py) for the upper and lower levels with [volatility-scaled paths and unscaled frequencies](../src/candle/intraday.py). [Hansen, Kim and Kimbrough](https://arxiv.org/abs/2109.12142) document recurring intraday and weekly variation in BTC volatility and volume.
- **Closing range.** Retain [EWMA, GARCH and HAR](../src/candle/models/stat.py) and [LightGBM scale and quantile models](../src/candle/models/gbm.py). They already test variance persistence, multiple lookbacks and nonlinear effects. For the 30-day undercoverage described in the [project limitations](../README.md#limitations), test a faster scale update against the existing ensemble using interval score, width and both tail miss rates. Wider bands alone can improve coverage.

[Xue and Zhou](https://doi.org/10.1016/j.jedc.2026.105416) report that previous-hour returns negatively predict subsequent 1–4h returns for many Binance pairs, including BTC. A [practitioner check on BTCUSDT](https://backtestdiscipline.com/research/bitcoin-hourly-return-reversal/) estimated a negative next-hour slope in January–August 2026, with uncertainty extending above zero. Both concern signed returns. Neither validates a 24h probability or a profitable strategy.

## Which inputs helped sharp-move forecasts?

Using the [warning replay](../scripts/replay_warnings.py) data and monthly splits, refit the classifiers after removing one group at a time. Keep the full model’s eligible rows and score disjoint UTC windows from 2021 through 12 December 2026 at 22:00 UTC. Each score averages upper and lower Brier errors. Lower is better.

| Window | Origins | Full model | Without UTC hour and weekend | Without 1h, 4h and 24h returns |
| --- | ---: | ---: | ---: | ---: |
| 1h | 50,978 | 0.067686 | 0.067924 | 0.067815 |
| 4h | 12,738 | 0.073518 | 0.073986 | 0.073615 |
| 24h | 2,117 | 0.077867 | 0.078205 | 0.077890 |

Removing signed returns improved the upper-side score and worsened the lower-side score at every horizon. The aggregate conceals that difference. These small changes are exploratory. Test them again on new data. At the 20% warning threshold, report both the fraction of warnings that missed and the fraction of actual events caught.

## Local models worth comparing

These checkpoints support local inference after download. The table is a feasibility review. Only Chronos has a [Candle adapter](../src/candle/models/tsfm.py).

| Checkpoint | What it adds | How to test it |
| --- | --- | --- |
| [Amazon Chronos-3 Mini](https://huggingface.co/amazon/chronos-3-mini), Apache 2.0, 46M parameters, 92.9 MB | Candle feeds 512 daily closes and requests quantiles with cross-learning disabled. The model also supports direct horizon maxima and minima. | First optional CPU experiment. Forecast the maximum of **hourly highs** and minimum of **hourly lows** separately for each horizon. Invert the resulting quantiles at each barrier, flag thresholds beyond the grid and check reliability. Closing quantiles alone cannot recover touches. |
| [Google TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch), Apache 2.0, 200M | Larger PyTorch alternative with forecast deciles. | Compare common quantiles and the 80% closing interval. Avoid inventing extreme tails for Candle’s 199-point grid. [TimesFM 3.0 weights](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE) restrict local use to noncommercial, nonproduction settings. |
| [Kronos-small](https://huggingface.co/NeoQuasar/Kronos-small), MIT, 24.7M plus tokenizer | Generates candlestick sequences. The [paper](https://arxiv.org/abs/2508.02739) lists Binance data and a June 2024 training cutoff. | Sample individual paths with fixed seeds. Check OHLC consistency and count hits before averaging. A rank-correlation gain says little about calibrated BTC probabilities. |
| [IBM Granite FlowState R1](https://huggingface.co/ibm-granite/granite-timeseries-flowstate-r1), Apache 2.0 | Compact zero-shot alternative returning nine quantiles. | Lower priority. Benchmark inference time and common closing quantiles if local memory limits the larger models. |

### Candle’s own comparison

The post-cutoff slice of local backtest `20261212T071911Z-553a2a` used daily origins from 16 January 2025, the first day after Chronos-3’s training cutoff, with outcomes through 12 December 2026. The [evaluation code](../src/candle/backtest/metrics.py) compares distributions on matched origins. Positive skill means lower continuous ranked probability score (CRPS) than the EWMA baseline.

| Horizon | Origins | HAR skill | LightGBM volatility skill | Final ensemble skill | Chronos skill | Chronos vs EWMA p-value | Chronos direction Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 day | 695 | +1.35% | +2.18% | +1.91% | −0.30% | 0.715 | 0.25338 |
| 7 days | 689 | +2.60% | +0.30% | +1.85% | +1.42% | 0.414 | 0.25603 |
| 30 days | 666 | +5.19% | +0.13% | +2.40% | +3.63% | 0.418 | 0.26848 |

These are saved results from `evaluation/rw_ewma_post_cutoff/common_scores.parquet` inside that run. Chronos trails HAR on all three point estimates and has higher direction error than even odds throughout. The 30-day windows overlap, covering roughly 22 disjoint periods. Settings were chosen with this history in view. **Keep Chronos as a challenger.**

A [preregistered index-futures preprint](https://arxiv.org/abs/2611.12141) found no improvement over no-change across 160 blind return comparisons. In a [working paper on BTC and ETH](https://tommasozeri.github.io/research/foundation-models-crypto-realized-volatility/), averaging foundation models with a calendar-adjusted log-HAR lowered 1h and 4h variance loss by 3–8%. That study uses five-minute returns and flags possible pretraining overlap. Its results motivate a volatility experiment. They give no estimate of Candle’s touch or direction accuracy.

Pin the checkpoint revision, library versions and input transformation. Score after the latest relevant pretraining cutoff ([Chronos-3 reports 15 January 2025](https://huggingface.co/amazon/chronos-3-mini#training-data)), or after checkpoint release where uncertain. Keep subsequent design choices separate from a truly prospective test. Benchmark cold and warm CPU time and peak memory locally before adding anything to the five-minute issue window. No paid endpoint or text steering is needed.

## Which public inputs merit collection?

| Input | Availability and test |
| --- | --- |
| Trades and order book | [Binance archives](https://github.com/binance/binance-public-data) provide candles, trades and aggregate trades. Spot archive timestamps switch to microseconds in 2025. Test five-minute realized variance and late-hour aggressive buying against the existing hourly buyer share. [Bitcoin order-flow evidence](https://arxiv.org/abs/2108.09750) concerns subsecond horizons. A persistent [depth stream](https://github.com/binance/binance-spot-api-docs/blob/master/web-socket-streams.md#how-to-manage-a-local-order-book-correctly) needs snapshot synchronization and gap resets. The browser’s [Coinbase ticker](https://docs.cdp.coinbase.com/exchange/websocket-feed/channels) tracks BTC-USD elsewhere and supplies no historical Binance depth. |
| Funding and implied volatility | Use [settled Binance funding](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History) only after publication. Leave outages missing. [BIS crash evidence](https://www.bis.org/publications/working-paper-1087-crypto-carry) concerns futures minus spot prices, a different quantity. Test [Deribit DVOL](https://docs.deribit.com/api-reference/market-data/public-get_volatility_index_data) first for incremental volatility information beyond realized ranges. |
| Open interest and liquidations | Test changes in [OKX BTC exposure](https://www.okx.com/docs-v5/en/#public-data-rest-api-get-open-interest) alongside past returns. Every contract has both sides. [Deribit flags](https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_instrument) describe executed trades. Candle’s last 1,000 fills can overlap between polls. Never sum snapshots. [Exchange reporting inconsistencies](https://ledger.pitt.edu/ojs/ledger/article/download/325/265) and [heterogeneous cascade precursors](https://arxiv.org/abs/2607.27070) warrant caution about advance warnings. |
| On-chain and ETF flows | [Coin Metrics Community](https://kb.talostrading.com/coinmetrics/packages/coin-metrics-community-data) offers a free subset. Even [exchange-attributed BTC inflows](https://arxiv.org/abs/2411.06327) showed weak directional evidence in one study. A sampled block’s gross outputs can include [change](https://developer.bitcoin.org/devguide/transactions.html#transaction-fees-and-change). Timestamp [ETF figures](https://www.tftc.io/bitcoin-etf-flows) at first receipt and preserve revisions. Count distinct releases alongside eligible hours. |
| Sentiment | [Weekly search attention](https://www.nber.org/system/files/working_papers/w24877/w24877.pdf) had predictive value in one study. [Daily out-of-sample tests](https://doi.org/10.1016/j.physa.2022.127379) found little support. Candle’s headline keywords measure something else. Compare against past returns and volume since [Fear & Greed](https://alternative.me/crypto/fear-and-greed-index/) already incorporates price and volume. |
| Macro | Use complete [BLS](https://www.bls.gov/schedule/) and [Fed](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) schedules to test risk around releases. An [intraday Bitcoin study](https://www.newyorkfed.org/research/staff_reports/sr1052.html) found little news response, while [IMF researchers](https://www.imf.org/en/publications/wp/issues/2023/08/04/the-crypto-cycle-and-us-monetary-policy-534834) linked tightening to a broad crypto factor. Release times cannot reveal surprise direction. Use [historical vintages](https://fred.stlouisfed.org/help/data/understanding-the-data/how-does-fred-update-its-database/) and actual publication times for values. |

**Check the collection clock first.** [Book, interest and liquidation readings](../src/candle/intelligence.py) expire after 15 minutes. A reading received at 12:03 misses the 12:00 cutoff and expires before 13:00. The [hourly workflow](../.github/workflows/refresh.yml) can therefore log many unusable samples. Run the local ten-minute watcher when collecting, inspect eligible hours with `candle intelligence --evaluate` and keep the [receipt-time filter](../src/candle/intel_eval.py). At the 12 December 22:00 UTC cutoff, the local archive had 95 snapshots. Only 17 closes qualified for each fast feed and 19–24 for the others. A monthly fit needs 2,160 completed, valid training rows per signal and horizon. The existing comparison tests incremental value against the original logit. Recheck any winner against the selected model for its horizon.

## What would count as an improvement?

1. Freeze versions, cutoffs, thresholds and review date. Use the same gap-free fit and test rows, train-only transforms and labels matured by each fit. Perturb later data to verify earlier forecasts stay unchanged. Predictive associations alone cannot establish causation.
2. Score fixed UTC non-overlapping windows first. Treat start-hour shifts, regimes and 21 feed comparisons as exploratory. Use [proper scores](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf) including Brier by side, interval score and CRPS for distributions. Report event counts, calibration, direction hits and the fraction of direction calls reaching 60% confidence. Compare on all eligible forecasts, including quiet hours.
3. Keep [timely live records](../src/candle/shadow.py) distinct from replay. Count missing issues. Hourly highs and lows can include a touch before publication. A claim of advance warning requires finer timestamps. At the [planned six-month review](phase-3-forecast-plan.md), resample paired loss differences in [weekly blocks](https://arch.readthedocs.io/en/latest/bootstrap/timeseries-bootstraps.html), accounting for multiple comparisons. Require improvement over incumbent and simple baselines with adjusted intervals below zero. About 180 non-overlapping daily cases can leave rare events unresolved.
