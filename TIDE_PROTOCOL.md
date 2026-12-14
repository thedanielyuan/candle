# Tide v1 evaluation plan

This is a historical test. Earlier Candle experiments already reported aggregate
Bitcoin results for much of 2026. The test is independent of Tide's training and
model selection, with no claim of a previously unobserved market period for the
project. Prospective results require a separate time-stamped record.

* Develop on completed hourly data with closes strictly before 1 January 2026
  00:00 UTC. Use expanding, purged splits for comparing designs on 2024 and 2025.
* Fit the selected specification once per target and duration. For the final
  test, every training outcome, scaler and distribution estimate must end
  **strictly before** 1 January 2026 00:00 UTC. Use identical fitted parameters
  throughout the test. No refits, threshold changes or calibration on test outcomes.
* Start test forecasts at 1 January 2026 00:00 UTC. Include deadlines through
  13 December 2026 00:00 UTC. Within each duration, advance by the full duration.
  Score every complete window. Count exclusions and never fill an exchange gap.
  The model can observe completed bars through the forecast origin, as in live use.
* Predict BTC/USDT and a fixed ex-Bitcoin basket. The basket holds equal weights
  of ETH, BNB, XRP, ADA, SOL, DOGE, LTC and LINK against USDT, rebalanced hourly,
  starting at 100 at each forecast origin. These are selected surviving assets,
  a proxy with selection bias. They do not represent the entire crypto market.
* Report 1, 4 and 24 hour forecasts. A pump or dump is a move of at least
  +/−1%, 2% and 5% respectively within the forecast window. For Bitcoin use
  highs and lows. For the basket use synchronized hourly closes only. Never
  average highs or lows reached at different times. Both sides can occur.
  Retain the project's 20% per-side threshold for warnings. Include 7 and 30 day
  closing price forecasts and results with their small non-overlapping sample counts.
* Evaluate all closing direction predictions against a strictly higher close
  (ties in price count as non-up). Compare accuracy with always up, Brier error
  with even odds and the training frequency, and median price MAE with no change.
  Report 80% coverage, event rates, Brier scores, alert precision, recall and
  false alarms. Include block-resampled uncertainty where supported. Any selective
  calls are supplementary and must include their denominator. No profit claims.
* Preserve the locked specification, split, input fingerprints, model identity,
  per-origin predictions, labels, counts and aggregate results. The holdout evaluates
  forecasts made at the close. A delayed live alert may arrive after a move.

## Locked before computing 2026 scores

Tide v1 fits a signed ridge projection with zero intercept and a log-range
projection, then rescales training paths within each closing direction. All
model choices came from pre-2026 data. The reference time is always UTC. For
4 hours, the grid starts at 00, 04, 08, 12, 16 and 20. For days it starts at
midnight. The two longer grids begin on 1 January and advance by 7 or 30 days.
Other starting hours can give different results. The live stream overlaps.

* The 1h and 4h calls require 60% probability on one side. Other horizons
  publish distributions only. All rows still contribute to direction scores.
* A warning of a move in either direction needs 50% risk of at least one
  barrier hit. The 4h window also reports cumulative probabilities of reaching
  the same 2% barrier by hours one and two. Longer windows use ±10% at 7d and
  ±20% at 30d for supplementary event scores.
* Use 2,000 block resamples for the historical intervals. Compare probabilities
  with a further reference built from the previous 30 days of observable
  outcomes for 1h, 4h and 24h. Limit that comparison to common rows.
* The development runs for 2024 and 2025 passed a separate check on 45,566
  rows. The following SHA-256 digests were recorded before scoring the final
  test. This local record is reproducible, without an external timestamp.

| Input | SHA-256 |
| --- | --- |
| Model, frame.py followed by law.py | `e59fc2ca15aaec2eb96db21160fdb7e058e64975764963d48fb1f6fd7e1012e9` |
| Evaluation, metrics.py followed by replay.py | `3e65f061b7c4d98dba9cf96ee0369708a44061faada7fa9ff1dfee12dfe1cedd` |
| Training data | `9b238fa35beaabab40c16651a5ca3f4486f2d20bfb4b074383d745b681d773aa` |
| Input data through the final deadline | `cf5443f8566b022395538cfc426760e26a509395b46d4bfd3502fab2493ee67d` |
