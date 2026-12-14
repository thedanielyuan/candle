# Eclipse dashboard

[Compare both versions](index.html) in a browser. Choose Desktop or Phone, then Before, Both or After. Open an image to see the original PNG.

| Viewport | Before | After |
| --- | --- | --- |
| Desktop · 1440 × 930 | [Original](before-desktop.png) | [Redesign](desktop.png) |
| Phone · 390 × 844 | [Original](before-phone.png) | [Redesign](phone.png) |

These are full-page Chromium captures of the generated Candle dashboard. The browser used the same fixed clock, 12 December 2026 at 22:00:46 UTC, with network updates disabled. The original templates came from `ef1d900`. The phone used touch emulation with device scale factor 2. The PNGs retain the CSS pixel dimensions of each full page.

The comparison replays a saved local market snapshot. The archive predated the hourly ensemble, so the existing Candle model supplied that outlook from the saved bars at the same verified 22:00 close. Both renders used that one input. The displayed quote was $48,003.67. The four-hour forecast used a $48,007 reference close, a $48,001 expected close and a $47,587–$48,405 closing range. Its deadline was 13 December at 02:00 UTC. All three embedded JSON payloads matched across versions.

## Additional views

- [Live quote on a phone](live-phone.png) shows an actual Coinbase trade on 13 December at 17:55 UTC. The Tide forecast below it is based on the 17:00 Binance close. Tide provides a median, labeled separately from the earlier ensemble’s expected value.
- [Price history and seven-day forecast](forecast-chart.png) uses the 12 December replay. The chart distinguishes historical closes from the forecast interval and its median.
- [Market and intelligence](market.png) and [price alerts](alerts.png) use the Tide snapshot issued on 13 December at 17:31 UTC. The alert editor distinguishes suggested one-hour levels from a saved, one-shot alert.
- [Two simultaneous warnings](warning-sample.png) uses **simulated test data**. Each side has its own odds and threshold. Both share the deadline. This example exercises the state in which a price can touch both levels in the same window.

## Rendering

Candle embeds a subset of Geist, a neutral first frame and projected lunar, cloud and night-light maps in one HTML document. See [map sources, projection details and font license](../../../src/candle/report/templates/assets/CREDITS.md). The scene is an illustration. The contact angle uses four-hour buying pressure, brightness uses the 24-hour range and the light at the rim reflects the selected window’s warning.

The renderer yields between layers and during the first calculation of the corona. It caches the sky, atmosphere and corona. Changing the warning only repaints the diamond. Motion pauses when the scene leaves the viewport, when the tab is hidden, on request or under reduced motion. With scripting disabled, a timestamped snapshot stays readable and the first frame has no warning color.

## Verification on 13 December 2026

- The default test run passed 1,401 tests in the working tree. A separate run with the dashboard files overlaid on the original revision passed all 1,256 default tests. The slower CLI and pipeline suites passed 18 more in the working tree. Nine new regression tests cover local assets, input preservation, saved and stale prices, simultaneous warnings, focus, alert suggestions and calendar deadlines.
- Each of Chromium 160 and WebKit 26.5 passed 471 checks on the comparison and test fixtures, plus 280 checks on the saved Tide output. These included 35 viewport sizes from 320 to 2560 px, switching horizons, late and missing readings, quote events, stale timestamps across midnight, expiry after waking a tab, keyboard and touch controls, scrolling, print and canvas fallbacks.
- The installed wheel produced the same HTML as the source tree for the saved Tide snapshot. The page validator ran against the original issue hour. The local comparison also passed 24 combinations of width, device and view.
- In a browser session, 34 live Coinbase trades matched the displayed cents. A separate 45-second public feed check displayed 209 trades. It simulated a 15-second loss of Coinbase messages. The first standby trade arrived 395 ms after the cut, and the first Coinbase trade arrived 38 ms after restoration. There were eight gaps longer than a second. A tab can miss alerts during gaps.
- In eight-second headless runs, browser animation callbacks averaged 60 per second with 95th-percentile intervals of 16.7–19 ms. All 445 synthetic trades reached the page across the desktop and phone runs in both engines. These figures measure browser scheduling on the development Mac. Physical phone frame rates and native notification delivery were not tested.

For a fresh dashboard, run `.venv/bin/candle dashboard --open` from the project root. The screenshots in this folder remain fixed.
