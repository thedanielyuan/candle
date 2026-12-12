"""Daily bars labelled by close time, from Binance hourly klines (plus Bitstamp daily bars).

For anchor hour ``a`` the bar labelled ``T`` (``T`` at hour ``a`` UTC) aggregates the hourly
bars whose open time lies in ``[T - 24h, T)``.  See :func:`build_bars` for the rules on
outages, the Bitstamp history extension, synthetic bars and variance imputation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from candle.config import get_settings
from candle.core import utc_index, utc_timestamp

from .availability import DAY, HOUR, prepare_raw

log = logging.getLogger("candle.features")

#: Floor of the Garman-Klass variance, used only when no history exists to impute from.
GK_FLOOR = 1e-12
_GK_K = 2.0 * np.log(2.0) - 1.0

#: A bar built from fewer hourly bars than this has no credible realized variance.
MIN_HOURS = 18
#: Number of earlier non-imputed bars whose mean variance replaces an imputed one.
IMPUTE_BARS = 7

#: Columns summed over the hours of a bar (all but ``volume`` exist only for Binance bars).
VOLUME_COLUMNS = ("volume", "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume")

#: Column order of the bars frame.
COLUMNS = (
    "open", "high", "low", "close", "volume", "rv", "gk_var",
    "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume",
    "n_hours", "synthetic", "bitstamp", "var_imputed",
)


@dataclass(frozen=True)
class BarInfo:
    """Provenance of a bars frame (goes into ``Dataset.meta``)."""

    first_binance_bar: pd.Timestamp
    splice_ratio: float | None
    n_bitstamp_bars: int
    n_bitstamp_closes: int
    n_synthetic_bars: int
    n_partial_bars: int
    n_var_imputed: int
    n_rv_rescaled: int


def build_bars(
    raw: Mapping[str, pd.DataFrame], *, anchor_hour: int = 0, start: Any = None, end: Any = None
) -> pd.DataFrame:
    """Gapless daily bars ending at ``anchor_hour`` UTC, labelled by their close time.

    Columns (all float64): ``open high low close volume rv gk_var`` (the
    :data:`candle.core.BAR_COLUMNS`), the other summed Binance volume columns
    ``quote_volume trades taker_buy_volume taker_buy_quote_volume``, ``n_hours`` (hourly bars
    present in the window), ``synthetic`` (1.0 for a flat filler bar), ``bitstamp`` (1.0
    where the prices come from Bitstamp: the whole bar, or only the close of a Binance bar
    whose last hour is missing, see below) and ``var_imputed`` (1.0 where ``gk_var`` was
    imputed, see below).

    * Binance-derived bars start with the first window lying entirely inside the hourly
      history.  The last bar is the newest window that has fully elapsed: by ``end`` if
      given (windows the hourly data does not reach are then outage fillers, as below, and
      a warning is logged), otherwise by the newest hourly bar (an outage at the very end
      of the data cannot be told from data not yet fetched, so no filler is invented).  A
      partial trailing window is never emitted.
    * ``rv`` is the sum of squared hourly close-to-close log returns; the first return of a
      bar is measured from the previous hourly close (the very first hour of the table,
      which has none, uses its own open).  When hours are missing, ``rv`` is rescaled to a
      24-hour equivalent, ``rv * 24h / span`` with ``span`` the time its returns cover (from
      the close before its first hour to its last close); a return across a gap inside the
      window already carries the gap's variance, so only uncovered time is extrapolated.
      With fewer than :data:`MIN_HOURS` hours ``rv`` is NaN.
    * ``gk_var`` is the Garman-Klass variance of the bar's OHLC.  It is imputed (and ``rv``
      set to NaN) for synthetic bars, bars built from fewer than :data:`MIN_HOURS` hours,
      bars whose close was taken from Bitstamp, Bitstamp bars without trades (zero volume: Bitstamp reports its outages as flat
      zero-volume bars, whose price is kept), bars whose high equals their low and bars
      with a non-positive estimate: such bars
      carry no credible variance, and a near-zero one would be a huge outlier in log
      variance.  The imputed value is the mean ``variance_proxy`` of the previous
      :data:`IMPUTE_BARS` bars that were not imputed themselves (causal), or
      :data:`GK_FLOOR` when there is no such bar yet.
    * A window with some hours aggregates what is there.  An empty window becomes, for
      ``anchor_hour == 0``, the Bitstamp bar of that day scaled to the Binance price level
      (ratio of the two closes on the latest earlier bar present in both, unscaled if there
      is none), and otherwise a flat synthetic bar at the previous close with zero volume.
    * The close is the price at the label time.  If the hourly bar closing at the label is
      missing, the hours present would end on an older price; for ``anchor_hour == 0`` the
      close is then the Bitstamp close of that day, scaled as above (knowable at the label:
      open + 24h), with ``high``/``low`` widened to contain it.  Without a Bitstamp bar for
      that day, and at other anchors (no Bitstamp bar ends there), the close of the last
      hour present is kept.
    * For ``anchor_hour == 0`` the history is extended back to ``start`` with Bitstamp
      daily bars (open time ``D`` labelled ``D + 24h``), back-adjusted by the ratio of the
      Binance and Bitstamp closes on the first bar present in both, so the spliced close
      series has no artificial jump.  Missing Bitstamp days become flat synthetic bars.

    ``start`` defaults to ``get_settings().history_start``; ``end`` builds as if now were
    ``end``.
    """
    bars, _ = assemble_bars(prepare_raw(raw, end), anchor_hour=anchor_hour, start=start, end=end)
    return bars


def check_anchor(anchor_hour: Any) -> int:
    """Validate an anchor hour (an integer 0..23) and return it as ``int``."""
    if isinstance(anchor_hour, bool) or not isinstance(anchor_hour, (int, np.integer)) or not 0 <= anchor_hour <= 23:
        raise ValueError(f"anchor_hour must be an integer in 0..23, got {anchor_hour!r}")
    return int(anchor_hour)


def _floor_grid(times: pd.DatetimeIndex | pd.Timestamp, anchor: pd.Timedelta):
    """Latest grid point (hour ``anchor`` of a UTC day) at or before each time."""
    return (times - anchor).floor("D") + anchor


def _ceil_grid(times: pd.Timestamp, anchor: pd.Timedelta) -> pd.Timestamp:
    """Earliest grid point at or after ``times``."""
    return (times - anchor).ceil("D") + anchor


def assemble_bars(
    tables: Mapping[str, pd.DataFrame], *, anchor_hour: int = 0, start: Any = None, end: Any = None
) -> tuple[pd.DataFrame, BarInfo]:
    """Bars from tables already passed through :func:`prepare_raw` (see :func:`build_bars`)."""
    anchor_hour = check_anchor(anchor_hour)
    anchor = pd.Timedelta(hours=anchor_hour)
    start_ts = utc_timestamp(get_settings().history_start if start is None else start)
    hourly = tables["btc_1h"]
    bitstamp = tables.get("btc_1d_bitstamp") if anchor_hour == 0 else None

    first_bar = _ceil_grid(hourly.index[0], anchor) + DAY
    data_end = hourly.index[-1] + HOUR  # completion of the newest hourly bar
    last_bar = _floor_grid(data_end if end is None else utc_timestamp(end), anchor)
    if last_bar < first_bar:
        raise ValueError(
            f"btc_1h has no complete {anchor_hour:02d}:00-anchored daily window "
            f"(hourly bars {hourly.index[0]} .. {hourly.index[-1]})"
        )
    if last_bar > _floor_grid(data_end, anchor):
        log.warning(
            "btc_1h ends at %s; the bars after it up to end=%s are outage fillers", data_end, utc_timestamp(end)
        )

    binance = _aggregate_hourly(hourly, anchor, first_bar, last_bar)
    rv_scale = binance.pop("rv_scale")
    rescaled = rv_scale.notna() & (rv_scale != 1.0) & (rv_scale.index >= start_ts)
    stale = binance.pop("stale_close").to_numpy() == 1.0
    binance = _repair_outages(binance, stale, bitstamp)
    splice_ratio = None
    if bitstamp is not None and start_ts < first_bar:
        ext, splice_ratio = _bitstamp_extension(bitstamp, binance, start_ts, first_bar)
        bars = pd.concat([ext, binance]) if len(ext) else binance
    else:
        bars = binance
    bars = bars.loc[bars.index >= start_ts]
    if bars.empty:
        raise ValueError(f"no complete daily bar at or after start={start_ts}")
    bars = bars.iloc[int(bars["close"].notna().to_numpy().argmax()):]  # never start on a filler without a price
    bars = _impute_variance(bars)
    bars = bars[list(COLUMNS)].astype("float64")
    bars.index = utc_index(bars.index)

    info = BarInfo(
        first_binance_bar=first_bar,
        splice_ratio=splice_ratio,
        n_bitstamp_bars=int(((bars["bitstamp"] == 1) & (bars["n_hours"] == 0)).sum()),
        n_bitstamp_closes=int(((bars["bitstamp"] == 1) & (bars["n_hours"] > 0)).sum()),
        n_synthetic_bars=int(bars["synthetic"].sum()),
        n_partial_bars=int(((bars["n_hours"] > 0) & (bars["n_hours"] < 24)).sum()),
        n_var_imputed=int(bars["var_imputed"].sum()),
        n_rv_rescaled=int(rescaled.sum()),
    )
    return bars, info


def _aggregate_hourly(
    hourly: pd.DataFrame, anchor: pd.Timedelta, first_bar: pd.Timestamp, last_bar: pd.Timestamp
) -> pd.DataFrame:
    """Binance windows on the full grid ``first_bar .. last_bar``; empty windows are NaN rows.

    Includes helper columns that the caller removes: ``rv_scale`` (the factor applied to
    ``rv``; 1.0 for complete coverage, NaN for empty windows) and ``stale_close`` (1.0 where
    the hourly bar closing at the label is missing, so the close is an older price).
    """
    opens = hourly.index.asi8
    close = hourly["close"].to_numpy()
    prev = np.r_[hourly["open"].to_numpy()[:1], close[:-1]]
    # each return runs from the previous hourly close (or the table's first open) to this close
    since = np.r_[opens[:1], opens[:-1] + HOUR.value]
    frame = pd.DataFrame({"r2": np.log(close / prev) ** 2, "since": since, "until": opens + HOUR.value},
                         index=hourly.index).join(hourly)
    labels = _floor_grid(hourly.index, anchor) + DAY
    keep = (labels >= first_bar) & (labels <= last_bar)
    grouped = frame[keep].groupby(labels[keep], sort=True)
    agg = grouped.agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        rv=("r2", "sum"), n_hours=("close", "size"), since=("since", "first"), until=("until", "last"),
    ).join(grouped[list(VOLUME_COLUMNS)].sum(min_count=1))
    scale = DAY.value / (agg["until"] - agg["since"]).astype(float)
    scale = scale.where(agg["n_hours"] >= MIN_HOURS)
    agg["rv"] = agg["rv"] * scale
    agg["rv_scale"] = scale
    agg["stale_close"] = (agg["until"].to_numpy() < agg.index.asi8).astype(float)
    grid = utc_index(pd.date_range(first_bar, last_bar, freq="D"))
    agg.index = utc_index(agg.index)
    out = agg.drop(columns=["since", "until"]).reindex(grid)
    out["n_hours"] = out["n_hours"].fillna(0.0)
    out["synthetic"] = 0.0
    return out


def _repair_outages(binance: pd.DataFrame, stale: np.ndarray, bitstamp: pd.DataFrame | None) -> pd.DataFrame:
    """Repair what Binance outages left: empty windows, and stale closes (``stale``).

    With Bitstamp (anchor 0 only), an empty window takes that day's Bitstamp bar and a stale
    close takes that day's Bitstamp close, both scaled by the ratio of the two closes on the
    latest earlier bar where both are genuine (unscaled if there is none).  Empty windows
    left over become flat synthetic bars; stale closes left over are kept.
    """
    out = binance.copy()
    out["bitstamp"] = 0.0
    empty = out["n_hours"].to_numpy() == 0
    stale = stale & ~empty
    if bitstamp is not None and (empty.any() or stale.any()):
        bs = _labelled(bitstamp).reindex(out.index)
        has_bs = bs["close"].notna().to_numpy()
        genuine = ~empty & ~stale & has_bs
        ratio = pd.Series(np.where(genuine, out["close"] / bs["close"], np.nan), index=out.index)
        ratio = ratio.ffill().fillna(1.0).to_numpy()  # latest earlier genuine bar (a row to fill is none itself)
        use = empty & has_bs
        for col in ("open", "high", "low", "close"):
            out.loc[use, col] = (bs[col].to_numpy() * ratio)[use]
        out.loc[use, "volume"] = bs["volume"][use]
        patch = stale & has_bs
        close = bs["close"].to_numpy() * ratio
        out.loc[patch, "close"] = close[patch]
        out.loc[patch, "high"] = np.fmax(out["high"].to_numpy(), close)[patch]
        out.loc[patch, "low"] = np.fmin(out["low"].to_numpy(), close)[patch]
        out.loc[use | patch, "bitstamp"] = 1.0
        if patch.any():
            log.info("took the close of %d bars missing their last hour from Bitstamp", int(patch.sum()))
        empty = empty & ~use
    if empty.any():
        out = _flat_fill(out, empty, volume_like=0.0)
        log.info("built %d flat synthetic bars for empty Binance windows", int(empty.sum()))
    return out


def _flat_fill(bars: pd.DataFrame, rows: np.ndarray, *, volume_like: float) -> pd.DataFrame:
    """Turn ``rows`` into flat synthetic bars at the previous close."""
    out = bars.copy()
    prev_close = out["close"].ffill()
    for col in ("open", "high", "low", "close"):
        out.loc[rows, col] = prev_close[rows]
    out.loc[rows, "volume"] = 0.0
    for col in VOLUME_COLUMNS[1:]:
        out.loc[rows, col] = volume_like
    out.loc[rows, "rv"] = np.nan
    out.loc[rows, "n_hours"] = 0.0
    out.loc[rows, "synthetic"] = 1.0
    out.loc[rows, "bitstamp"] = 0.0
    return out


def _labelled(bitstamp: pd.DataFrame) -> pd.DataFrame:
    """Bitstamp daily bars relabelled by close time (open + 24h)."""
    out = bitstamp.copy()
    out.index = utc_index(bitstamp.index + DAY)
    return out


def _bitstamp_extension(
    bitstamp: pd.DataFrame, binance: pd.DataFrame, start: pd.Timestamp, first_bar: pd.Timestamp
) -> tuple[pd.DataFrame, float | None]:
    """Back-adjusted Bitstamp bars for labels in ``[start, first_bar)``."""
    bs = _labelled(bitstamp)
    real = binance.loc[(binance["n_hours"] > 0) & (binance["bitstamp"] == 0), "close"]
    overlap = real.index.intersection(bs.index)
    if overlap.empty:
        log.warning("btc_1d_bitstamp does not overlap the Binance bars; history is not extended")
        return binance.iloc[:0], None
    first_common = overlap[0]
    ratio = float(real.loc[first_common] / bs.loc[first_common, "close"])
    before = bs.loc[(bs.index >= start) & (bs.index < first_bar)]
    if before.empty:
        return binance.iloc[:0], ratio
    grid = utc_index(pd.date_range(before.index[0], first_bar - DAY, freq="D"))
    ext = pd.DataFrame(index=grid, columns=binance.columns, dtype="float64")
    src = before.reindex(grid)
    for col in ("open", "high", "low", "close"):
        ext[col] = src[col] * ratio
    ext["volume"] = src["volume"]
    ext["n_hours"] = 0.0
    ext["synthetic"] = 0.0
    ext["bitstamp"] = 1.0
    missing = src["close"].isna().to_numpy()
    if missing.any():
        ext = _flat_fill(ext, missing, volume_like=np.nan)
    log.debug("extended history with %d Bitstamp bars (ratio %.6f at %s)", len(ext), ratio, first_common)
    return ext, ratio


def _impute_variance(bars: pd.DataFrame) -> pd.DataFrame:
    """Set ``gk_var`` (imputed where not credible), blank ``rv`` there, add ``var_imputed``."""
    out = bars.copy()
    o, h, l, c = (out[col].to_numpy(dtype=float) for col in ("open", "high", "low", "close"))
    gk = 0.5 * np.log(h / l) ** 2 - _GK_K * np.log(c / o) ** 2
    n_hours = out["n_hours"].to_numpy()
    no_trade = (n_hours == 0) & (out["volume"].to_numpy() == 0.0)  # flat Bitstamp outage bars
    mixed = (n_hours > 0) & (out["bitstamp"].to_numpy() == 1.0)  # Binance hours, Bitstamp close
    imputed = (
        (out["synthetic"].to_numpy() == 1.0)
        | ((n_hours > 0) & (n_hours < MIN_HOURS))
        | mixed
        | no_trade
        | (h == l)
        | ~(gk > GK_FLOOR)
    )
    rv = np.where(imputed, np.nan, out["rv"].to_numpy(dtype=float))
    proxy = np.where(np.isnan(rv), gk, rv)[~imputed]  # variance_proxy of the credible bars
    # mean proxy of the IMPUTE_BARS most recent credible bars before each row
    trailing = pd.Series(proxy).rolling(IMPUTE_BARS, min_periods=1).mean().to_numpy()
    last_credible = np.cumsum(~imputed) - 1 - (~imputed)  # credible bars strictly before each row, minus one
    fill = np.where(last_credible >= 0, trailing[np.maximum(last_credible, 0)] if len(trailing) else GK_FLOOR, GK_FLOOR)
    out["rv"] = rv
    out["gk_var"] = np.where(imputed, fill, gk)
    out["var_imputed"] = imputed.astype(float)
    if imputed.any():
        log.debug("imputed the variance of %d bars", int(imputed.sum()))
    return out
