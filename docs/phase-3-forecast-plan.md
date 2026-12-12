# Phase 3 · Improve Bitcoin forecasts and prove the improvement

Written 11 December 2026 for Candle. This is a proposed work plan. The only completed work below is the initial historical comparison.

**First priority — improve the 24-hour direction forecast.** Use the hourly prices already on disk to test a simpler alternative. Keep the 1-hour model as the reference and test the 4-hour forecast separately. The seven new market feeds can continue collecting in parallel.

## What the first comparison showed

Historical replay from 2021 through the 11 December 2026 22:00 UTC close, using only outcomes available by that time. Reversal predicts the opposite of the preceding move over the same duration. For example, after a down day it predicts an up day.

| Forecast | Nonflat moves | Candle direction correct | Reversal correct | Candle probability error | Simple model probability error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 hour | 50,944 | 53.57% | 52.69% | 0.24819 | 0.24936 |
| 4 hours | 12,731 | 53.44% | 54.19% | 0.24869 | 0.24862 |
| 24 hours | 2,116 | 49.86% | 53.07% | 0.25133 | 0.25039 |

The probability columns use Brier score, the average squared error of the probability of a higher close. Lower is better. The simple model learns that probability from one input, whether the previous move was down. Both models used the same rows and monthly fitting schedule in [Candle’s hourly model](../src/candle/direction.py). Flat closes count as at-or-below for probability scoring and are excluded from direction accuracy.

The table uses Candle’s standard UTC boundaries. I also shifted the start hour and repeated the direction comparison. Candle beat reversal in **1 of 4** four-hour schedules and **1 of 24** daily schedules. The schedules overlap, so these are checks on timing sensitivity. Choosing the best hour after seeing the results would overstate performance.

## Work in order

### 1. Make the comparison repeatable · Start now

- [ ] **Evaluation agent** — Add the simple probability model and a breakdown by UTC start hour to `candle hourly --diagnostics`. Preserve the standard boundaries as the primary comparison. Report all hours, sample sizes, probability errors and direction accuracy.
- [ ] **Model agent** — Test the simple model first at 24 hours, then at 4 hours. Compare both with the current model and the historical rate of upward moves. Keep the 1-hour model unchanged. Review results by year and market condition, including periods of high volatility.
- [ ] **Review agent** — Reproduce the table at the fixed cutoff. Verify that changing later prices cannot change earlier predictions, missing hours stay missing, and every model sees the same completed training examples.

**Deliverable** — One reproducible report showing where the simpler model helps, where it fails and how often each model gives a clear signal. The historical replay guides development. It cannot confirm future accuracy.

### 2. Test on future closes · Start after the replay passes review

- [ ] Freeze the candidate version, scoring rules and review date before recording results. Run it beside the current forecast in the [experimental ledger](../src/candle/shadow.py). Preserve the existing five-minute issue deadline. Never reconstruct missed live predictions.
- [ ] In **Track record**, show matched forecasts, missing or late runs, probability error, direction accuracy, and how often a forecast of 60% or higher proved correct. Show the fraction of forecasts that met that threshold.
- [ ] Use the first 30 days to check data quality. For a performance decision, plan an initial six-month evaluation on non-overlapping windows. Use paired weekly blocks to estimate uncertainty and account for testing both horizons. If evidence is inconclusive, keep the current forecast and define a new review period before collecting more results.

**Decision rule** — Consider replacing a horizon only if the candidate reduces probability error against both the current model and the historical up rate, the adjusted 95% confidence intervals for both differences lie below zero, and directional accuracy at least matches the current model and reversal. Report results separately by horizon. Require manual review before deployment. These are proposed criteria, with no automatic model changes.

### 3. Keep collecting the seven feeds · In parallel from day one

- [ ] **Data agent** — Track the last successful check, eligible closes, missing hours and source outages per feed. Flag gaps from machine sleep or a stopped watcher. Preserve actual receipt times.
- [ ] **Evaluation agent** — Use [the existing comparison](../src/candle/intel_eval.py) to test each feed on identical closes with and without that input. Each monthly fit requires 2,160 usable, completed hourly training examples. With uninterrupted coverage starting 11 December, **1 April 2027** is the earliest eligible monthly fit. Scoring begins when later predictions mature. Gaps can delay it.
- [ ] Treat the 21 feed and horizon combinations as exploratory. Confirm any promising result on a separate period of future forecasts before considering adoption.

### 4. Improve price ranges separately

- [ ] Test whether faster volatility adjustment improves the 30-day range. In the [2026 replay through 11 December](../reports/analysis/bitcoin-range-coverage.html), only 199 of 315 closes fell inside the intended 80% range. These windows overlap.
- [ ] Compare coverage, average width and penalties for missed closes across years. Require better interval scores and coverage closer to 80% on subsequent data before changing the range. The 80% target describes where closes should land. Direction accuracy measures a different outcome.

## Current read-only checks

Run these commands from the project directory. The first shows existing diagnostics. The new comparisons in step 1 still need implementation.

```sh
.venv/bin/candle hourly --diagnostics
.venv/bin/candle intelligence --evaluate
```

See [the current collection rules and feed limitations](../README.md#testing-new-market-inputs). The watcher needs the Mac awake and the dashboard process running to collect observations.
