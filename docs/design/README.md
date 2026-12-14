# Eclipse

## Current dashboard

[Compare desktop and phone screenshots](eclipse-review/index.html) · [Read the rendering and verification notes](eclipse-review/README.md)

The matching screenshots use the same quote, hourly close, forecast and browser time in both versions. The review also shows the daily chart, Market, price alerts and a simulated pair of warnings.

## Earlier design rounds

The owner chose [Eclipse](eclipse/index.html). The jury ranked the first pass fourth and advanced [Koi](koi2/), [Tide](tide2/) and [Beast](beast2/) for a second pass. The prototype rankings below are preserved.

| Live page | Desktop | Phone |
|---|---|---|
| Final | [1440 px](eclipse-final/desktop.png) | [390 px](eclipse-final/phone.png) |
| First review | [Desktop](eclipse-final/round-1/desktop.png) | [Phone](eclipse-final/round-1/phone.png) |
| Second review | [Desktop](eclipse-final/round-2/desktop.png) | [Phone](eclipse-final/round-2/phone.png) |

Two screenshot reviews led to a larger live price, clearer contrast on the lunar disk, an explicit price and time for the forecast comparison, an absolute UTC alert deadline and a simpler phone header. Captures use the generated single-file page and real exchange trades. The timestamps and prices differ between shots.

The original canvas layers use a seeded sky, curved atmosphere, cloud and light textures, radial plasma and a moving diamond ring. The 24h price range controls brightness, four-hour taker flow shifts the flare, and the selected warning changes the light. Tap a marker to inspect a range boundary. That version used system fonts and generated the entire scene locally.

At 1440 × 930, an eight-second headless Chromium 160 run on the development Mac with GPU acceleration disabled averaged 60.0 animation callbacks/s (95th percentile interval 16.7 ms) while processing 98 trades. This measures browser scheduling on one device. The cached shimmer updates at most about 12 times/s on desktop and 5 times/s on narrow screens. It stops offscreen, on pause and with reduced motion. The forecast remains usable without canvas. Checks covered widths from 320 to 1920 px, four lighting states and alert expiry.

## Eight worlds for Candle

[Contact sheet](contact-sheet.png) · Three independent judges saw only the desktop and phone screenshots. Lower rank sums win. Each prototype uses the same 13 December 2026 14:00 UTC snapshot. Open the HTML to switch forecast windows.

| Rank | Concept | Art / reader / brand | Review |
|---|---|---|---|
| 1 | [Koi](koi/index.html) · Trading pressure as two fish circling a pond | 2 / 2 / 1 | Best identity. Enlarge the warning odds. |
| 2 | [Tide](tide/index.html) · Price targets as waterlines | 3 / 1 / 2 | Fastest read. Needs market context. |
| 3 | [Beast](beast/index.html) · The bull and bear in a comic showdown | 1 / 4 / 4 | Best thumbnail. Crowded digits. |
| 4 | [Eclipse](eclipse/index.html) · Orbital paths through the range | 4 / 3 / 3 | Median steals focus from spot. |
| 5 | [Pinball](pinball/index.html) · Price levels as bumpers | 5 / 5 / 5 | Mobile separates the two halves. |
| 6 | [Bloom](bloom/index.html) · A flower shaped by odds | 8 / 6 / 6 | Spot gets lost. |
| 7 | [Clay](clay/index.html) · A toy balancing the market | 6 / 7 / 8 | Charming, little explanation. |
| 8 | [Rail](rail/index.html) · A railway junction for future closes | 7 / 8 / 7 | Tracks imply incorrect endpoint odds. |

Each folder has `desktop.png` and `phone.png`. The earlier [Horizon](horizon/), [Broadsheet](broadsheet/) and [Signal](signal/) studies were rejected before this round.
