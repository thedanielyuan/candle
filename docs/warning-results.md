# Pump and dump warnings

**Most warnings were false alarms.** At a fixed 20% trigger, the four-hour model caught
423 of 1,116 pumps and 477 of 1,228 dumps. The chance of a dump in a flagged window
was 32.5%, compared with 9.6% across all eligible windows. A flag means elevated risk.
It cannot identify the minute of a move or its cause. A quiet reading cannot rule one out.

## Replay through 12 December 2026, 22:00 UTC

Binance BTCUSDT. The model observes each close and forecasts a touch during the
following complete bars, including moves that reverse before the deadline.
The tests use fixed UTC boundaries from 2021, with no overlapping windows within
a horizon. A single window can hit both sides. Live hourly issues can overlap.

| Event | Windows | Event rate | Hits / alerts | Hit rate | False alerts / alerts | False positive rate | Events caught |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1h +1% | 50,978 | 8.3% | 1,688 / 4,779 | 35.3% | 64.7% | 6.6% | 39.7% |
| 1h −1% | 50,978 | 8.9% | 1,909 / 5,660 | 33.7% | 66.3% | 8.1% | 41.9% |
| 4h +2% | 12,738 | 8.8% | 423 / 1,257 | 33.7% | 66.3% | 7.2% | 37.9% |
| 4h −2% | 12,738 | 9.6% | 477 / 1,469 | 32.5% | 67.5% | 8.6% | 38.8% |
| 24h +5% | 2,117 | 9.1% | 55 / 198 | 27.8% | 72.2% | 7.4% | 28.6% |
| 24h −5% | 2,117 | 9.7% | 64 / 209 | 30.6% | 69.4% | 7.6% | 31.2% |

False positive rate divides false alerts by windows without the event. Hit rate
divides correct alerts by alerts. Events caught divides hits by all events.

| Mean Brier over both sides | New logistic models | Prior scaled paths | Unscaled frequency |
|---|---:|---:|---:|
| 1h | .067686 | .070562 | .077420 |
| 4h | .073518 | .075104 | .081908 |
| 24h | .077867 | .078577 | .083369 |

Probability errors fell on the matched sample. At 24h the previous method caught
more events at the same threshold (62 pumps and 75 dumps) while issuing more
false alarms (193 and 197). This history informed the design. The threshold is
an operating choice and has no claim to optimality. Tests assume observation at
the close. A late issue can follow a touch, and hourly bars cannot distinguish
that case. Treat the separate live record as the next test.

## How to reproduce

Run `.venv/bin/python scripts/replay_warnings.py --as-of 2026-12-12T22:00Z` from the
project with the hourly cache. The script reads only local data. Compare probabilities
and alerts on the same rows. Later data revisions may affect the result.

At each month start two ridge logistic regressions per horizon use up to two years of
completed paths, a minimum 4,320 training rows and at least 20 positive and negative
examples on each side. Inputs are log average hourly high-low log ranges over 1, 6,
24 and 168 hours, signed log returns over 1, 4 and 24 hours, UTC clock sine and cosine
and weekend status. Each fit standardizes its own training data and caps standardized
features at five standard deviations. The penalty adds 0.0025 times the squared slopes
to mean log loss. [Prior research](forecast-research.md) motivates the clock features.
Gaps invalidate any affected path. When the classifiers lack history Candle retains
its original volatility-scaled path estimate and withholds warnings. Closing ranges
continue to use the original scenarios.
