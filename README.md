# candle

[Open Candle](https://thedanielyuan.github.io/candle/) for the latest Bitcoin quote, closing price forecasts for 1, 7 and 30 days
ahead, and an [experimental hourly outlook](#experimental-hourly-outlook). It uses free public
data. Viewing the dashboard needs no account or API key. You can also run it locally.

**Not financial advice.** The daily forecast has shown no reliable directional advantage.
The hourly model is experimental and needs live evaluation. See [Limitations](#limitations).

## Local quick start

On macOS, double-click **Candle Dashboard.command** in the project folder to open the dashboard
in watch mode. Keep its terminal window open for updates, and press Ctrl+C to stop.

```sh
uv run candle dashboard --open          # refresh and open the dashboard once
uv run candle dashboard --watch --open  # keep it updated until Ctrl+C
```

If the project already has a working environment, use `.venv/bin/candle` in place of
`uv run candle` to keep its installed optional models. The first run downloads market data
and runs the full backtest, which takes several minutes. Subsequent runs reuse cached work.

**Forecast** opens on the one-day outlook. Choose a period to change the summary and chart
together. The arrow shows which outcome the model favors relative to the last hourly close,
with the estimated probability underneath. A lean is slight when the favored outcome has
more than a 50% chance and at most a 60% chance. Exactly 50% shows “Even odds”.
The orange line shows past closes. The three purple prices mark the high end of the
80% closing range, the median forecast and the low end. A new live quote leaves the
forecast unchanged.

**Market** has price history, sharp move risk and market signals. **News** lists recent
headlines. **Track record** shows how the forecasts performed.

Use **Price alerts** for a one-shot alert above or below your chosen levels. You can leave
one field blank. The first live quote to reach a level triggers a banner and disarms both
levels. Desktop notifications require a separate opt-in and browser support. Keep the tab
open. Backup snapshots cannot trigger alerts. A move can go undetected if the stream
drops, the browser suspends the tab or the computer sleeps.

### Experimental hourly outlook

On **Forecast**, scroll below the daily chart for higher and at-or-below odds and an
80% closing range for the next 1, 4 and 24 hours. The reference price is the latest
completed hourly close. Changing the daily period or getting a new quote leaves these
estimates unchanged. An **Up** or **Down** signal requires at least 60% probability
on the corresponding side before rounding. Otherwise the card reads **No clear signal**.
The 60% cutoff is a display rule. It carries no guarantee of 60% accuracy.

The market label describes the preceding day. **High volatility** means the last 24
hours' average log high-to-low range reached 1.5 times the weekly average. Otherwise,
**Bullish** or **Bearish** means the daily log return reached one positive or negative
standard deviation, using the past week's hourly return volatility scaled to one day.
The remaining closes are **Sideways**. The label is recorded before the outcome.

The experimental model runs separately from the daily ensemble and the sharp-move
estimates. Its 24-hour closing range can differ from both. A forecast needs an unbroken
recent week of prices and volume, buyer-initiated volume, and enough completed training
examples. The Bitstamp fallback lacks the required buyer data. The daily forecast and
sharp-move estimates can still run when hourly direction is unavailable.

```sh
.venv/bin/candle hourly                    # review the cache without issuing a forecast
.venv/bin/candle hourly --diagnostics      # measure the contribution of each group of inputs
.venv/bin/candle hourly --diagnostics --json
```

**How it learns.** At the start of each UTC month, one regularized logistic regression
per horizon learns from up to two prior years of completed outcomes, with at least
2,160 valid training rows. The seven predictors are 1-, 4- and 24-hour returns scaled
by volatility, buyer-initiated volume shares over 1 and 4 hours, relative volume and
the position of the close between the hour's low and high. Standardization uses training
rows only. No missing hour is bridged. Each range uses the past 90 days of completed
returns scaled to current volatility, measured with equal weights on the last 6, 24
and 168 hours' average log high-to-low ranges. The 10th and 90th percentiles give the
two endpoints. The interval score penalizes both wide ranges and the size of misses.

**How to evaluate it.** In **Track record**, compare the historical replay with the
separate live results. Historical tests start in 2021 on fixed UTC boundaries, every
hour for 1h, every four hours for 4h and at midnight for 24h. All three can issue at
each live hourly close, so longer live windows overlap. A reversal predicts up after a
negative move of the same duration, and down otherwise. Directional hit rates exclude
unchanged closes. A 50/50 prediction receives half credit. Probability scores count
flat closes with the at-or-below outcome. Lower Brier scores mean smaller squared
probability errors. The reference probability uses that month's training up rate.

The diagnostics command removes one predictor group at a time and repeats the historical
test on the same rows. A positive change in Brier score after removal favors keeping that
group. This check does not select features or modify the model. In the 11 December 2026
replay, the 1-hour model scored 53.57% against 52.69% for reversal. The 4-hour and 24-hour
models trailed reversal. These backtests guided development and cannot establish future
performance. No experimental model is automatically promoted to the daily ensemble.

**Forward tracking.** Keep the dashboard launcher open for hourly refreshes. Forecasts
issued within five minutes of the hour are recorded once per model and close in
`artifacts/shadow.jsonl`. Late snapshots remain visible but do not enter this record.
A first run that takes too long starts tracking at the next timely refresh. Reopening the
dashboard, refreshing news, running `candle report` and reviewing the cache cannot fill in
missed hours. Scores require completed, gap-free candles through the deadline. The
snapshot separates pending forecasts from those missing data. Touch scores cover the
whole window from the close, including up to five minutes before issue. Hourly bars
cannot identify which side of the issue time a touch fell on.

The JSON results include probability calibration by bucket, all forecasts and signals
only, recent scores for origins in the past 30 days, performance by market condition,
adaptive and unscaled interval scores, and the existing sharp-move model's live scores.
For live `brier_gap`, a negative value favors the model over its training baseline.
New model versions get separate records.

### Testing new market inputs

See the [Phase 3 forecast plan](docs/phase-3-forecast-plan.md) for the next experiments,
the initial comparison against reversal and the proposed criteria for changing a forecast.

Open **Market → Market intelligence** to see the source and timestamp for each
reading. **News** shows the keyword classification of recent headlines.
**Track record → Market inputs under evaluation** compares the hourly direction
model with a version that adds one input at a time. Neither version changes the
published model automatically.

| Input | What the experiment measures |
| --- | --- |
| [Coinbase BTC-USD](https://docs.cdp.coinbase.com/api-reference/advanced-trade-api/rest-api/public/get-public-product-book) | Bid minus ask size divided by their sum across the best 20 prices on each side. Orders can be cancelled. |
| [OKX open interest](https://www.okx.com/docs-v5/en/#public-data-rest-api-get-open-interest) | Outstanding BTC-USDT perpetual exposure in BTC. The total alone cannot tell which direction traders favor. |
| [Deribit liquidation trades](https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_instrument) | Share of sampled BTC perpetual dollar volume with a liquidation flag. Successive samples of up to 1,000 trades can overlap. |
| [Bitcoin transactions](https://mempool.space/blocks) | Fraction of non-coinbase transactions with at least 100 BTC in gross outputs in one sampled block. Outputs can include [change](https://developer.bitcoin.org/devguide/transactions.html#transaction-fees-and-change) and internal transfers. Owners and trading intent are unknown. |
| [The Commoner Bitcoin ETF Tracker by TFTC](https://www.tftc.io/bitcoin-etf-flows) | Latest reported US spot Bitcoin ETF net flow in USD. Data provided by SoSoValue. Session dates may precede publication or revision. |
| Headline tone | Positive minus negative titles divided by the number of eligible Bitcoin titles over 24 hours, up to 12. Keyword matching can miss context. |
| [BLS](https://www.bls.gov/schedule/) and [Federal Reserve](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) calendar | Number of scheduled CPI, PPI, jobs and FOMC releases in the next 24 hours. The FOMC time assumes the usual 2 pm Eastern slot. Partial calendars stay out of the experiment. |

Candle timestamps a snapshot when requests finish. At each close the test uses
the latest snapshot already received. Missing, expired and failed readings stay
out of the matched sample. Revisions are visible only from the time Candle
receives them. The numerical research log excludes headline text, links and
transaction identifiers. Earlier readings cannot be reconstructed by reloading
today's data.

**Eligible hours** count hourly closes with valid model inputs and a timely reading.
Both models train on the same examples and predict the same later closes. A monthly
fit needs 2,160 completed training examples per input and horizon in the preceding
two years. That requires at least 90 days at one valid example per hour. Repeated
checks within an hour do not shorten this period. Scores remain pending until later
test windows finish. The table shows the change in Brier score after adding the
input and the number of non-overlapping tests. Negative values indicate smaller
probability errors in that sample. Small improvements across many comparisons can
occur by chance. Check performance on further unseen data before adopting an input.

```sh
.venv/bin/candle intelligence --refresh       # check feeds and log a snapshot
.venv/bin/candle intelligence --evaluate      # compare observed signals offline
.venv/bin/candle intelligence --evaluate --json
```

### Reading sharp move risk

Under **Market**, expand **Sharp move risk** to see the odds of touching a price at any
point in the next 1, 4 or 24 hours from the last completed hourly close.

| Window from hourly close | Pump threshold | Dump threshold |
|---|---:|---:|
| 1 hour | +1% | −1% |
| 4 hours | +2% | −2% |
| 24 hours | +5% | −5% |

These defaults live in `candle.intraday.WINDOWS`. They describe price changes
only. Either, both or neither level can be touched during a window, so the two probabilities
need not add up to 100%. The median and 80% range describe the **close** at the deadline.
The timestamp matters. The estimate covers the full window from the hourly close even if
part of it has already elapsed. The ticking spot quote does not change the forecast.

For each horizon the model replays up to 365 days of completed hourly paths. It scales log
returns and high/low excursions by current volatility divided by volatility at each past
origin, capped between ⅓ and 3. Volatility is the average of the one-day and seven-day
mean hourly log high/low ranges. A half-count in each outcome avoids declaring certainty.
Missing paths are excluded. Estimates require a complete recent week and at least 2,160
usable paths per horizon. The dashboard compares these odds with unscaled historical rates.

**Track record** replays up to 365 daily origins at the forecast hour, using only completed
paths at each origin. The Brier score averages the squared probability errors of both
threshold events. A lower value indicates a smaller error in that sample. The comparison
can change across UTC hours. It does not establish an ability to time direction. The
intraday 24-hour range and the ensemble's one-day range come from different models.

`candle forecast` prints the forecast, writes an HTML report to `reports/latest.html` and a public page
to `reports/site/index.html` (see [The public page](#the-public-page)), and appends the forecast to the
ledger. Later runs are incremental and take well under a minute.

## Commands

| command | what it does |
|---|---|
| `candle dashboard [--watch] [--open] [--no-update] [--json] [--jobs N] [--no-tsfm]` | Runs the forecast pipeline and prints intraday risk and headlines. `--json` adds `direction`, `shadow`, `intraday`, `market`, `news`, `intelligence` and `intelligence_evaluation` to the regular forecast summary. Watch mode requires online, non-JSON output. |
| `candle hourly [--diagnostics] [--json]` | Evaluate the hourly model and its live record from the cache. Optional diagnostics refit the model without each group of inputs. This command writes no forecasts. |
| `candle intelligence [--refresh] [--evaluate] [--json]` | Read cached market context. Add `--refresh` for online collection or `--evaluate` to replay archived observations. Neither option issues price forecasts. |
| `candle update [--full] [--source NAME]...` | Fetches new rows from each source and prints the state of the cache. `--full` rebuilds tables from the start of their history. |
| `candle backtest [--start DATE] [--models a,b,c] [--jobs N] [--fresh] [--no-tsfm]` | Walk-forward backtest of every model, the ensemble and the benchmarks from `--start` (default 2016-01-01), then a leaderboard per horizon and a plain conclusion. Completed blocks are cached and reused; `--fresh` recomputes everything. |
| `candle forecast [--no-update] [--json] [--open]` | Updates the data (unless `--no-update`), brings the backtest up to the latest daily close, forecasts from the newest complete hourly bar, appends to the ledger, writes the report and the public page. `--json` prints only JSON; `--open` opens the report. |
| `candle report [--open]` | Re-renders `reports/latest.html` and the public page from the saved results without running any model. |
| `candle status` | Shows how fresh each data table is and which results exist. |

Global options: `-v/--verbose` logs each step on stderr; `--version`. Commands exit with code 1 and a
one-line message for expected problems (no data yet, stale prices, unknown model names) and code 2 for
usage errors. `python -m candle` works the same as `candle`.

If the hourly price table cannot be updated because its exchange is unreachable, `candle update`
says so; run `candle update --full --source btc_1h` to rebuild it (from Bitstamp when Binance cannot
be reached; incremental updates never splice two exchanges).

## How a forecast is made

1. **Data** (`candle update`): hourly BTCUSDT from Binance (back-adjusted with Bitstamp daily closes
   before 2017-08), on-chain activity and valuation (Coin Metrics), perpetual funding (Binance),
   implied volatility (Deribit DVOL), the Fear & Greed index, stocks / dollar / gold / rates (Yahoo
   Finance), stablecoin supply (DefiLlama) and Wikipedia page views. Stored under `data/raw/`.
2. **Features**: about 130 indicators per daily bar, each using only data published by the bar's close.
3. **Models**, each producing 199 quantiles of the log return for every horizon:

   | role | models | used for |
   |---|---|---|
   | benchmark | `rw_hist`, `rw_ewma` | the yardsticks every score is measured against |
   | member | `garch`, `har`, `gbm_vol`, `gbm_q` | combined into the ensemble |
   | challenger | `gbm_ridge`, `gbm_tilt`, `chronos` | scored, never part of the forecast |
   | ensemble | `ens_equal`, `ens_weighted` | equal and accuracy-weighted averages of the members |
   | final | `final` | `ens_weighted` with its ranges recalibrated to its recent record: **the forecast shown** |

4. **Backtest**: every model is refitted every 30 days on data up to that day only and forecasts each
   following day's origin (00:00 UTC closes). Scores are the CRPS (lower is better), its skill
   against both benchmarks with a Diebold-Mariano p-value, interval coverage, and the direction hit
   rate next to the rate of always saying "up". The report and the command line give one verdict per
   horizon: "a small but clear edge" only when `final` beats both benchmarks with p < 0.001, "a small
   edge, on modest evidence" when it beats both with p < 0.05, and otherwise "no demonstrable edge",
   naming the benchmark it cannot be told apart from.
5. **Live forecast**: every model is fitted once on the daily data up to the last 00:00 UTC close and
   forecasts from the newest complete hourly bar (a dataset whose daily bars close at that hour). The
   members are combined and calibrated with the ensemble state as of that midnight. Prices are
   `close * exp(quantile)`; targets are exactly 1, 7 and 30 days after the origin.

Daily model fitting happens in worker processes (`--jobs`, default: all cores but two); PyTorch-based
Chronos runs in its own serial lane. The `candle` process itself never imports PyTorch or LightGBM.

## Files

Everything lives under the project directory, or under `$CANDLE_HOME` if set.

```
data/raw/                      raw tables (one parquet file + metadata per source)
data/raw/news.json             last successful snapshot of Bitcoin headlines
data/raw/intelligence.json     latest market readings, source details and display timestamps
artifacts/intelligence.jsonl   append-only numerical snapshots with UTC receipt times
artifacts/backtest/            block cache of the walk-forward backtest (one file per model and 30-day block)
artifacts/runs/<run id>/       the current backtest run: run.json (configuration, data range, code and
                               library versions, ensemble configuration, the test of the median
                               against no change, timings), failures.json, ensemble forecasts and
                               weight history, the ensemble state used live, and the evaluation tables
artifacts/current.json         which run is current (replaced atomically when a run completes)
artifacts/live/forecast.json   forecasts, calibration, hourly market snapshot, intraday risk, issue-time news
artifacts/ledger.jsonl         daily forecasts, one JSON line per hourly origin
artifacts/shadow.jsonl         timely hourly experiments and sharp-move estimates, one JSON line per model and origin
reports/latest.html            the latest report; reports/forecast-<UTC time>.html keeps each issued one
reports/site/index.html        the dashboard, rewritten with every forecast and report
reports/bitcoin-prices.csv     completed OHLCV bars with UTC close times, market and period
```

The block cache is keyed on a fingerprint of the model code (`candle/core.py` and `candle/models/*.py`),
the walk-forward engine (`candle/backtest/engine.py` and `_engine_worker.py`) and the installed
versions of the libraries that compute forecasts (numpy, pandas, scipy, statsmodels, arch, lightgbm,
scikit-learn, torch, chronos-forecasting, transformers), so changing a model or upgrading one of those
libraries starts a fresh backtest automatically; each cached block is also checked against the data
it was computed from, so revised data is recomputed where it matters. Once a new run is published,
cached blocks made under an older fingerprint are deleted (the backtest says how much it removed). A
saved run made with another ensemble configuration is also redone.

### The ledger

`artifacts/ledger.jsonl` gets one record per live origin (the hour the forecast starts from); running
`candle forecast` again in the same hour does not add a second one. Each record holds the issue and
origin times, the origin price, tool and model versions, the ensemble weights and, per horizon, the
target time, the chance of finishing higher and quantiles at 2.5, 5, 10, 25, 50, 75, 90, 95 and 97.5%
as both log returns and prices. A horizon *matures* once the hourly bar closing at its target time is
in the data; the report and `candle forecast` then show matured counts, 50/80/95% range hit rates,
mean pinball loss and direction hits next to the always-up rate. Unreadable lines are skipped with a
warning, never fatal.

New entries also include an `intraday` list when sufficient data exists. It records the
original probabilities, thresholds and closing ranges. The live ledger summary scores
the daily forecasts. The separate intraday table shows historical walk-forward results.

### `candle forecast --json`

```json
{
  "issued_at": "2026-12-11T03:20:00Z", "origin": "2026-12-11T03:00:00Z", "origin_price": 92000.0,
  "spot": {"price": 92050.0, "time": "...", "source": "..."},
  "model": "final",
  "horizons": [{"days": 1, "target_time": "...", "median": 0, "lo_80": 0, "hi_80": 0, "lo_95": 0,
                "hi_95": 0, "prob_up": 0.52, "always_up_rate": 0.53}, ...],
  "track_record": [{"days": 1, "issued": 1, "matured": 0, "coverage_80": null, "hit_rate": null,
                    "always_up_rate": null, "pinball": null, "next_due": "..."}, ...],
  "backtest": {"run_id": "...", "start": "...", "end": "...",
               "horizons": [{"days": 1, "n": 0, "crps_skill_vs_rw_ewma": 0, "p_value_vs_rw_ewma": 0,
                             "crps_skill_vs_rw_hist": 0, "p_value_vs_rw_hist": 0, "coverage_50": 0,
                             "coverage_80": 0, "coverage_90": 0, "coverage_95": 0, "hit_rate": 0,
                             "hit_rate_se": 0, "hit_ci_low": 0, "hit_ci_high": 0,
                             "always_up_hit_rate": 0, "p_value_vs_always_up": 0}, ...]},
  "failures": [{"model": "...", "phase": "...", "message": "..."}],
  "report": "/path/to/reports/forecast-20261211T032000Z.html",
  "site": "/path/to/reports/site/index.html",
  "ledger": {"appended": true, "records": 1}
}
```

Prices are in USD (strictly, USDT); missing values are `null`; times are UTC ISO 8601.

## The public page

### GitHub Pages

The public [Candle repository](https://github.com/thedanielyuan/candle) holds the
engine, tests and workflow on `main`, and historical data and numerical logs on
`state`. [GitHub Pages](https://thedanielyuan.github.io/candle/) serves a validated
Actions artifact containing just `index.html`. Generated HTML stays out of `main`.
Local commands never publish. See the [operator cutover guide](docs/cutover.md)
and [public history audit](docs/public-audit.md) before first setup.

The [refresh workflow](https://github.com/thedanielyuan/candle/actions/workflows/refresh.yml)
checks for a current UTC forecast at 1 and 19 minutes past each hour. It runs on
public `thedanielyuan/candle` from `main` only. An existing current-hour page skips
the build. A visible HTTPS tab checks for an updated file every two minutes.
Live quotes update separately. Leave the tab open for price alerts.

[GitHub schedules](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)
can be delayed, dropped or disabled after 60 days without repository activity.
Check forecast time separately from quote time. Late runs cannot backfill the
five-minute live evaluation window. A missing hourly close, invalid page or failed
state update prevents deployment and leaves the last good forecast in place.

### Operating the hosted dashboard

- Set **Settings → Pages → Source** to **GitHub Actions** and allow deployments
  from `main` in the `github-pages` environment. Use only
  [standard public runners](https://docs.github.com/en/billing/concepts/product-billing/github-actions)
  and [public Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).
  Leave cache storage at the included limit. The artifact expires after one day.
  No deploy key, custom token or paid service is needed.
- **Run workflow** on `main` with **Refresh even when this hour is already published**
  to retry or roll out a change. The first run per repository or numerical profile
  can take longer. Caches are disposable and scoped to the repository. The workflow
  uses `--no-tsfm`, which skips the optional Chronos comparison.
- The public `state` branch holds seed Parquet files and metadata under `data/raw`.
  Under `artifacts` it tracks only `ledger.jsonl`, `shadow.jsonl` and
  `intelligence.jsonl`. Use an audited copy of that branch. Never add local reports,
  credentials or browser data. The [state check](scripts/stage_state.py) requires
  unchanged byte prefixes and limits new text to model labels and timestamps. Review
  its allowlist when changing versions or log formats. The workflow pushes normally
  to `state` and fails on concurrent edits. Local logs remain independent.
- Hourly raw data and compatible backtests have separate cache keys. Deleting
  caches leaves the logs intact. Hosted runners can miss Binance futures funding.
  **Market → Market signals → 8h funding** marks observations older than 12 hours
  at forecast time as stale. The model treats them as missing after three days.
- The [validator](scripts/validate_pages.py) checks freshness and content. Only
  the deploy job gets Pages and OIDC write permissions. **Disable workflow** stops
  new updates. The last successful snapshot remains available until unpublished.

### Page contents and local updates

`reports/site/index.html` contains all charts, forecasts, headlines and scripts in one file.
The forecast chart shows three days of history per forecast day, when available, and
connects the model's estimates between forecast dates. Under **Market**, the history
chart samples hourly closes for 24H, 7D and 30D, daily closes for 1Y and weekly
closes for All. The separate CSV includes every available hourly bar and earlier Bitstamp
daily OHLCV data without back-adjustment. Exchange outages can leave gaps. Sharp moves in
the historical list compare closes in overlapping windows, so one move can appear several times.

While the page is visible or a price alert is armed, the browser subscribes to the
[Coinbase BTC-USD ticker and heartbeat](https://docs.cdp.coinbase.com/exchange/websocket-feed/channels).
The price updates to the cent as trades arrive. **Live** shows the exchange's trade time
in UTC and disappears when the trade is a second old by your device's clock or the
connection drops. A quiet market can leave the last trade on screen with **As of**.
Network delay, a slow browser or an inaccurate device clock can affect freshness.

If streaming fails, the browser reconnects automatically and checks for backup snapshots
every 30 seconds from Coinbase, then CoinGecko and Binance. **Snapshot** shows the fetch
time because these feeds can be cached. If all feeds fail, the last price stays on screen.
Alert settings use the tab's session storage when available. The tab makes no news requests.
Article links open the original publisher.

`--watch` refreshes forecasts and input comparisons after each hourly close.
It checks headlines, order book, open interest and liquidation trades about every ten
minutes. To limit downloads, a fresh block sample, ETF reading or calendar can be
reused for 55 minutes, four hours or six hours respectively.
`--watch --open` opens the file with `?watch=1` so the visible tab reloads the saved page
every two minutes, except while editing an alert or protecting one that could not be saved.
Stop the process with Ctrl+C and close the watch tab to stop reloading. A normal snapshot
does not refresh forecasts on its own. A warning appears after the first hourly window ends.

## Network access

`candle update` refreshes market data. Online `candle dashboard` and `candle forecast` also
fetch a ticker (Binance, then Coinbase, Kraken, Bitstamp) and Bitcoin headlines from
CoinDesk, Cointelegraph, Decrypt and Bitcoin Magazine. Feeds are deduplicated and filtered
to up to 12 recent Bitcoin/BTC titles. The published forecast excludes news. The separate
market experiment records its numerical headline score. Cached news is marked stale after six hours, after a day without
a new headline or on a failed refresh. Headlines older than seven days are excluded at
render time. Use `--no-update` for cached market data and headlines.

Online forecasts, watch refreshes and `candle intelligence --refresh` also
contact the public sources in [Testing new market inputs](#testing-new-market-inputs).
The browser reads those snapshots from the generated page. The command
`candle intelligence` without `--refresh` uses only local files, including during
evaluation.

The HTTP user agent is `candle/0.1`. The first time Chronos runs it downloads its
weights (`amazon/chronos-3-mini`, about 93 MB) anonymously from huggingface.co into the local Hugging
Face cache. `--no-tsfm` leaves Chronos out; if PyTorch is not installed it is left out automatically.
`candle hourly`, `candle report` and `candle status` never touch the network. The public page, once opened in a browser,
fetches the live price itself (see [The public page](#the-public-page)).

## Limitations

- **The daily ensemble has no demonstrated ability to call direction.** Bitcoin rose more often than it fell, so a forecast
  that leans "up" scores a hit rate above 50% from that drift alone. No model has beaten simply
  always saying "up" with statistical significance in that daily backtest. Read the chance of finishing higher as "the range
  is centred slightly above today's price", not as a call.
- **The skill is small, and it is in the width of the range.** In the 2016–2026 backtest the final
  forecast's CRPS skill against the recent-volatility benchmark (`rw_ewma`) and the long-run-history
  benchmark (`rw_hist`) is +1.0% and +3.4% at 1 day (both p < 0.001): a small but clear edge; +1.4%
  and +2.3% at 7 days (both p = 0.001): a small edge, on modest evidence; and +2.3% (p = 0.005) and
  +1.2% (p = 0.27) at 30 days: no demonstrable edge, because at 30 days it cannot be told apart from
  `rw_hist`. Its median is no more accurate than assuming the price stays where it is (typical miss
  2.28% against 2.29% at 1 day, 6.53% against 6.57% at 7 days, 15.32% against 15.56% at 30 days;
  p = 0.13, 0.30 and 0.33).
- **Ranges adapt slowly to a change of regime.** The final calibration looks back four years, so
  after calm years the ranges can be too narrow when turbulence returns: in 2026 the 30-day 80%
  range held only about 63% of the time (every model, the benchmarks included, fell short that year).
- **30-day evidence is thin.** Ten years of daily origins give only about 130 non-overlapping 30-day
  periods, so 30-day coverage and skill figures are uncertain.
- **The calibration setting was strengthened after seeing the backtest.** The prior that pulls the final
  forecast's spread factors towards 1 (`calib_prior_n` in `candle/backtest/ensemble.py`) was 15 in the
  first full backtest and was raised to 60 after it and an independent audit. With 15, at 30 days the
  calibration step made the ranges of `ens_weighted` about 13% narrower for a CRPS gain of 0.44% that
  cannot be told from noise (p = 0.46), and the 30-day 80% ranges held 77.8% of the time instead of
  83.2%, with 7.3% of outcomes below the 5% quantile. With 60 the step narrows them by about 7.5%,
  they hold 79.9% of the time, and 6.8% of outcomes fall below the 5% quantile. Because the setting
  was chosen with this backtest in view, the calibration it reports for the final forecast benefits
  slightly from hindsight; `ens_weighted`, which has no such setting, is scored next to it.
- **The design was developed with this history in view.** Which models to use, and their settings,
  were chosen by people who could see Bitcoin's past. The backtest guarantees that each forecast used
  only information available at its time; it cannot guarantee that the design would have been chosen
  without hindsight. Only forecasts logged prospectively can provide a fully out-of-sample record.
- **The live `rw_hist` uses history from 2017-08 only.** Datasets anchored at an hour other than
  midnight cannot use the older Bitstamp daily series, so the `rw_hist` shown beside today's forecast
  draws on less history than the backtested one. It is a benchmark and does not feed the forecast.
- **Data is stored as latest revised, not as first published.** On-chain data, stablecoin supply and
  Yahoo futures closes can be revised after the fact; the backtest sees the revised values, a mild
  look-ahead only partly offset by publication lags.
- **The price is Binance BTCUSDT**, not BTC/USD: USDT traded up to about 6% away from the dollar in
  October and November 2018. Before 2017-08 the series is Bitstamp BTC/USD, back-adjusted.
- **Chronos' score is optimistic twice over**: its pretraining data runs to 2025-01-15, so most of
  the backtest may be in its training set, and its settings were chosen on this same history.
  `candle backtest` also reports its skill on origins after 2025-01-15 only; it is a challenger and
  never part of the forecast.
- **Not financial advice.** Nothing here tells anyone to buy, sell or hold anything.

## Development

```sh
uv run pytest -n 8                              # fast suite (no network)
HF_HUB_OFFLINE=1 uv run pytest -n 6 -m slow     # slow suite: engine processes, end-to-end runs
uv run pytest -m network                        # live endpoints
```

The end-to-end tests run the whole pipeline and the command line on synthetic data in a temporary
`CANDLE_HOME`, without network.
