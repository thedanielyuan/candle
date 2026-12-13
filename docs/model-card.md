# Candle BTC forecast model card

**January–November 2026 historical test.** The frozen ensemble called direction correctly 52.21% of the time at 1h, 52.97% at 4h and 47.15% at 24h. Its direction Brier score was worse than v2 at every horizon. The clearest improvement was in **1h price barrier probabilities**. About 69% of those alerts were false alarms.

## Direction leaderboard

Higher hit rates and lower Brier scores are better. Each model used the same 8,015 hourly, 2,003 four-hour and 333 daily forecasts. Hits exclude one flat hourly close and give half credit at even odds. Brier measures mean squared error for the probability of a strictly higher close, including flat closes.

| Model | 1h hits | 1h Brier | 4h hits | 4h Brier | 24h hits | 24h Brier |
|---|---:|---:|---:|---:|---:|---:|
| coin | 50.00% | 0.250000 | 50.00% | 0.250000 | 50.00% | 0.250000 |
| persistence | 47.90% | 0.254596 | 45.93% | 0.256569 | 49.85% | 0.252650 |
| v1 | 52.08% | 0.249375 | 52.52% | 0.249993 | 46.55% | 0.251980 |
| v2 | 52.08% | 0.249375 | 53.77% | 0.249264 | 50.15% | 0.250959 |
| boost | 51.65% | 0.249426 | 52.52% | 0.249323 | 49.85% | 0.251937 |
| sequence | 52.03% | 0.249649 | 49.63% | 0.250064 | 49.55% | 0.251272 |
| regime | 52.00% | 0.249343 | 52.72% | 0.250197 | 44.14% | 0.252334 |
| micro | 51.70% | 0.249395 | 51.62% | 0.249659 | 45.65% | 0.251131 |
| quantile | 51.90% | 0.249362 | 52.67% | 0.249508 | 47.75% | 0.251636 |
| barrier | 51.88% | 0.249404 | 51.92% | 0.249686 | 48.65% | 0.251799 |
| **ensemble** | 52.21% | 0.249408 | 52.97% | 0.249867 | 47.15% | 0.251249 |

## What was frozen

Development used January 2023 through December 2025. For each horizon, we averaged the two models with the lowest development Brier scores among v1, v2 and six challengers. We chose one pair for direction and another for the average of the upper and lower barrier scores. The direction pair also supplied the mean return and 10th and 90th percentiles. A least-squares slope capped between 0 and 1.5 scaled the average direction probability's distance from 50%.

| Horizon | Direction and range | Slope | Barrier probabilities | Development hits | Test hits, 95% interval |
|---|---|---:|---|---:|---:|
| 1h | regime + sequence | 1.0195 | boost + sequence | 54.35% | 51.36%–53.05% |
| 4h | regime + quantile | 1.0451 | quantile + boost | 53.92% | 50.64%–55.13% |
| 24h | v2 + quantile | 1.0038 | quantile + regime | 52.90% | 42.23%–51.89% |

Inputs use completed hourly prices, volume, taker flow and calendar features. Monthly fits use two trailing years of completed hourly labels with a 24h embargo. Earlier test months can enter later fits. Scoring uses disjoint UTC windows per horizon and excludes outcomes ending outside the partition.

## What the comparisons support

Each difference below is ensemble Brier minus v2 Brier. Negative values favor the ensemble. Brackets give marginal 95% intervals from resampling the same UTC weeks for both models.

| Horizon | Direction difference [95%] | Barrier difference [95%] | Adjusted p, barriers |
|---|---:|---:|---:|
| 1h | +0.000033 [-0.000148, +0.000210] | -0.000673 [-0.000962, -0.000418] | 0.0066 |
| 4h | +0.000603 [-0.000134, +0.001368] | -0.000451 [-0.000985, +0.000141] | 1.0000 |
| 24h | +0.000290 [-0.000564, +0.001107] | +0.000572 [-0.000337, +0.001575] | 1.0000 |

The one-sided tests used 19,999 centered weekly bootstrap draws and a Bonferroni correction with a conservative allowance for 132 comparisons across models, targets, baselines and horizons. **No direction model beat v2 or the coin benchmark after correction.** Even the ensemble's 1h direction comparison against the coin moved from p = 0.0267 to adjusted p = 1.00.

Only two barrier comparisons passed the 5% threshold. The 1h ensemble’s barrier score stayed below v2’s after omitting any one month. At 4h, sequence beat v2 by 0.000682 (adjusted p = 0.033), but development had selected quantile and boost. The 4h ensemble retains that original pair. No barrier comparison passed against the coin model's historical event rates.

## Confidence and trading costs

Each cell gives the ensemble's nonflat forecast count, hit rate and marginal 95% interval. The bands use the more likely side's probability.

| Horizon | 50% to under 55% | 55% to under 60% | At least 60% |
|---|---|---|---|
| 1h | 6,798 · 51.69% [50.56%–52.69%] | 1,204 · 55.40% [53.10%–57.67%] | 12 · 25.00% [0.00%–50.00%] |
| 4h | 1,705 · 53.67% [51.05%–56.22%] | 298 · 48.99% [43.55%–54.54%] | 0 calls |
| 24h | 333 · 47.15% [42.23%–51.89%] | 0 calls | 0 calls |

Only the 1h middle band meets the display rule for forecasts strictly above 55% with at least 50 observations and a lower bound above 50%. No band qualifies for high conviction. These descriptive intervals use 500 weekly resamples and carry no multiple-testing correction.

The 12 hourly calls at 60% or higher averaged **−53.54 basis points per trade** after 20 basis points for round-trip fees and slippage (95% interval −87.44 to −18.74). The stress test assumes immediate fills at the reference close, signs the close-to-close return by direction and ignores funding. Neither longer horizon triggered a trade. These observations cannot establish profitability.

## Warning quality

An alert fires independently on each side at a predicted touch probability of at least 20%. Precision and false share are the fractions of alerts that hit and missed, respectively. The false positive rate is the fraction of windows without a touch that triggered an alert.

| Horizon and move | Alerts | Precision | False share | False positive rate | Recall |
|---|---:|---:|---:|---:|---:|
| 1h +1% | 265 | 31.32% | 68.68% | 2.38% | 21.90% |
| 1h −1% | 310 | 30.97% | 69.03% | 2.82% | 22.75% |
| 4h +2% | 56 | 30.36% | 69.64% | 2.05% | 17.71% |
| 4h −2% | 71 | 25.35% | 74.65% | 2.79% | 17.14% |
| 24h +5% | 2 | 50.00% | 50.00% | 0.32% | 5.88% |
| 24h −5% | 4 | 25.00% | 75.00% | 0.94% | 6.67% |

## Limits and reproduction

Earlier v2 work had already used aggregate 2026 outcomes. This single historical period spans 48–49 calendar weeks, and dependence between weeks can weaken the inference. The correction covers only this contest's Brier comparisons. Reserve closes from 14 December 2026 onward for a prospective check without retuning.

From the repository root with the original hourly snapshot at `data/raw/btc_1h.parquet`, reproduce the frozen selection (`e9e42b2`) and test in order.

```sh
uv run python scripts/contest.py development
uv run python scripts/contest.py test
```

The [protocol](lab/protocol.md) specifies the split and eligibility rules. The [development scores](lab/development.json) and [test scores](lab/test.json) include log loss, calibration error, mean absolute return error, interval coverage and weekly uncertainty estimates.
