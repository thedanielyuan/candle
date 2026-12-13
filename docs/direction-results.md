# Bitcoin hourly direction replay

Through **12 December 2026 at 22:00 UTC**, the four-hour blend reduced probability error
and raised direction accuracy by 0.97 percentage points versus the previous model.
The 24-hour reversal estimate gained 3.21 points, but **its advantage over even odds
is uncertain**. All choices used this history. Future forecasts must establish whether
the gains persist. The experimental hourly model leaves the daily ensemble and closing
ranges unchanged.

## Matched results

Each cell shows **Brier score / direction accuracy**. A lower Brier score means a
smaller mean squared probability error. The primary sample starts in 2021 on fixed UTC
boundaries, every hour, every four hours or at midnight. Each row uses the same origins
as its competitors for that horizon.

| Method | 1 hour | 4 hours | 24 hours |
| --- | ---: | ---: | ---: |
| **Selected v2** | **0.248187 / 53.57%** | **0.248185 / 54.42%** | **0.249161 / 53.09%** |
| Previous seven-input logit (v1) | 0.248187 / 53.57% | 0.248692 / 53.45% | 0.251319 / 49.88% |
| Training up rate | 0.250030 / 50.19% | 0.250043 / 50.08% | 0.251128 / 49.27% |
| Even odds | 0.250000 / 50.00% | 0.250000 / 50.00% | 0.250000 / 50.00% |
| Previous sign only, logistic regression | 0.249366 / 52.68% | 0.248618 / 53.91% | 0.250388 / 50.83% |
| Symmetric reversal | 0.249371 / 52.68% | 0.248359 / 54.18% | 0.249161 / 53.09% |
| Equal blend of v1 and symmetric reversal | 0.248475 / 53.03% | 0.248185 / 54.42% | 0.249903 / 51.77% |
| Seven inputs with bounded returns | 0.248018 / 53.77% | 0.248198 / 53.71% | 0.250937 / 50.87% |

| Horizon | All closes | Nonflat | Always up | Reverse last move | v2 signals | v2 signal accuracy | v1 signals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 hour | 50,971 | 50,968 | 50.34% | 52.68% | 1,641 (3.22%) | 59.29% | 1,641 |
| 4 hours | 12,737 | 12,737 | 50.83% | 54.18% | 5 (0.04%) | 3 of 5 | 224 |
| 24 hours | 2,117 | 2,117 | 49.27% | 53.09% | 0 | — | 14 |

Brier scores include flat closes as at-or-below. Direction accuracy excludes flats and
gives 50/50 forecasts half credit. Signals are the subset of nonflat cases with at least
60% probability on either side before rounding. The longer horizons rarely reach this
threshold. Five calls provide very little evidence about signal accuracy.

## Why the choices differ

- **1 hour** keeps v1 as the [planned reference](phase-3-forecast-plan.md). Applying
  `tanh` to the three volatility-scaled returns before standardization scored slightly
  better. That exploratory result needs fresh data. The diagnostics also compare bounded
  returns alone, both the matching horizon and all three together.
- **4 hours** averages the v1 probability and the symmetric reversal probability. The
  equal blend improved on either alone on the primary schedule. Its Brier lead over
  the bounded seven-input model is tiny.
- **24 hours** uses one estimated reversal success rate. Reversal calls up after a
  negative move of the same duration and at-or-below otherwise. With `k` correct
  binary calls in `n` training rows, the probability of a higher close is
  `(k + 0.5) / (n + 1)` after a negative move and its complement otherwise. Pooling
  both directions avoids estimating a separate market drift. A rate below 50% would
  favor continuation. The sign-only logistic model still fits an intercept.

At each UTC month start the fits use up to two years of hourly origins with outcomes
complete by that instant, including a label that just matured. At least 2,160 usable
rows are required. Training windows may overlap. Tests within each schedule are disjoint.
All candidates use the same valid seven-input rows, including buyer volume, and exclude
paths crossing missing bars. Both interval estimates must be available for scoring.
Market conditions use only data through the origin. Removing returns in the diagnostics
sets the symmetric component to even odds. Other groups have no effect on the 24-hour
model. Archived market feed experiments retain the seven-input v1 control.

## Sensitivity and uncertainty

The four-hour and 24-hour Brier scores beat v1 in each year and each market condition.
Direction accuracy fell for both in 2025. During high volatility, four-hour accuracy
rose from 52.58% to 55.51% across 890 windows, while 24-hour accuracy fell from
55.92% to 54.61% across 152. At 24 hours, even odds had a lower Brier score in 2022,
2025 and 2026.

Shifting the UTC start through every possible offset, v2 beat v1 on Brier score in
4 of 4 four-hour schedules and 23 of 24 daily schedules. Direction accuracy improved
in 3 of 4 and 23 of 24. The schedules overlap. They measure timing sensitivity and
cannot be counted as independent trials.

The intervals below use 50,000 paired resamples of Monday-starting UTC weeks, retaining
each week's observations and weighting each forecast equally. They use percentile
endpoints with a Bonferroni adjustment for six comparisons at 95% family confidence.
Negative gaps favor v2.

| Horizon | Reference | Brier gap | Adjusted interval |
| --- | --- | ---: | ---: |
| 4 hours, 311 weeks | v1 | −0.000507 | −0.000929 to −0.000081 |
| 4 hours | Training up rate | −0.001857 | −0.002542 to −0.001173 |
| 4 hours | Even odds | −0.001815 | −0.002512 to −0.001112 |
| 24 hours, 310 weeks | v1 | −0.002157 | −0.004078 to −0.000235 |
| 24 hours | Training up rate | −0.001967 | −0.004027 to +0.000162 |
| 24 hours | Even odds | −0.000839 | −0.002506 to +0.000857 |

These exploratory intervals assume independent weeks and omit uncertainty from model
selection. The 24-hour result falls short of the proposed evidence standard against
the training up rate. No retrospective test fulfills the plan's prospective review.
The model identifier `hourly_direction_v2` keeps newly issued scores separate from
`hourly_logit_v1`. Missed live forecasts stay missing.

## Reproduce offline

Run from the project root with the local Binance BTCUSDT hourly cache. The first
command reviews the latest cache. The second prints the fixed-cutoff replay, including
all models, signal counts, annual results, market conditions, UTC offsets and paired
weekly intervals. Neither command issues a forecast.

```sh
.venv/bin/candle hourly --diagnostics --json
PYTHONPATH=src .venv/bin/python - <<'PY'
import json
import pandas as pd
from candle.direction import diagnose_direction

bars = pd.read_parquet("data/raw/btc_1h.parquet")
result = diagnose_direction(bars, as_of="2026-12-12 22:00Z")
assert result["origin"] == "2026-12-12T22:00:00Z"
print(json.dumps(result, indent=2, allow_nan=False))
PY
```

Using `2026-12-11 22:00Z` instead reproduces the phase 3 table in the
`previous`, `sign_logit` and `reversal_hit_rate` results. Updated historical candles
can change a replay even at a fixed cutoff.
