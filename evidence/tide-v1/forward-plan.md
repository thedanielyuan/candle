# Tide v1 prospective observation plan

Recorded locally on 13 December 2026 at approximately 18:14 UTC, after the first issue and before the first hourly outcome. This is an operational check. Local timestamps and hashes have no independent witness.

## Observation window

Count every scheduled UTC close from 13 December 2026 18:00 through 14 December 2026 16:00 inclusive. The final forecast can be recorded up to 16:05. Score only outcomes through 16:00 on 14 December. Use the same frozen fit as the [historical test](../../TIDE_PROTOCOL.md). Do not adjust parameters, cutoffs, hours or definitions in response to these outcomes.

There are 23 scheduled issue slots. With complete on-time records, the window permits 22 one-hour and 19 four-hour outcomes per market. Report missed issues, missing observations and pending outcomes. Forecasts of 24 hours, 7 days and 30 days have no elapsed outcomes in this check. The 4h outcomes overlap, and BTC and the equal-weight crypto basket are correlated. Do not combine them into an independent sample or claim statistical confidence.

* Retain the first issue for an origin if issued between the close and five minutes after it, inclusively. No retrospective predictions.
* For each target use the signed direction of the close from the reference, mean absolute error of the median, mean absolute error of the unchanged reference, 80% closing coverage, alerts, actual events and hits. Retain the probability and threshold from each issue. Evaluate only completed windows.
* Verify BTC and the eight starting basket prices against raw public bars. Keep any disagreement visible. Bitcoin barriers use hourly highs and lows. Basket barriers use simultaneous hourly closes. A move during the first minutes can precede delivery.
* Store the observed issues and results separately from the historical evidence. The model used the same public sources for training and live data. No API keys or remote inference are involved.

## Initial record

The first issue used the 13 December 18:00 UTC close. It was recorded at 18:00:39.002049 UTC with BTC/USDT at 48,004.70. The one-hour median was 47,977.01 and the model assigned 43.00% to a higher close. The corresponding basket median was 99.9703 with a 45.45% probability of a higher close. Neither reached a direction call or a side warning.

| Item | SHA-256 |
| --- | --- |
| First ledger line, including its final newline | `79a51ef274b5972ff0e1d2566e9dbfd31d3a8b9b102f459c0b20f1624f74baee` |
| Fitted parameters | `1d0a4a70f70154f5d0c81ab26def028b11b0da35c721926da28acd2ba51abee8` |
| Historical protocol file | `2a751c59306b8692c6e257a35544d4ac8baa6c311ae0bfb554fce6a5288db441` |
