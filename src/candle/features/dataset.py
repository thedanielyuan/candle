"""Raw tables -> :class:`candle.core.Dataset` (daily bars plus the causal feature matrix)."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from candle.config import get_settings
from candle.core import Dataset, utc_timestamp

from ._ops import safe_log
from .availability import asof_join, freshness, is_daily, prepare_raw
from .bars import assemble_bars, check_anchor
from .catalog import FEATURES
from .external import (
    MACRO_INPUTS,
    dvol_native,
    fng_native,
    funding_native,
    macro_native,
    onchain_native,
    stablecoins_native,
    wiki_native,
)
from .market import bar_features

log = logging.getLogger("candle.features")

#: Native-frequency transforms per raw table; each result is joined by that table's rule
#: (``_INPUTS`` names the raw column behind each feature where columns differ in delay).
_NATIVE: dict[str, Callable[[dict[str, pd.DataFrame]], pd.DataFrame]] = {
    "onchain": lambda t: onchain_native(t["onchain"]),
    "funding": lambda t: funding_native(t["funding"]),
    "dvol": lambda t: dvol_native(t["dvol"]),
    "fng": lambda t: fng_native(t["fng"]),
    "macro": lambda t: macro_native(t["macro"], t["btc_1h"]),
    "stablecoins": lambda t: stablecoins_native(t["stablecoins"]),
    "wiki": lambda t: wiki_native(t["wiki"]),
}
_INPUTS: dict[str, dict[str, str]] = {"macro": MACRO_INPUTS}


def build_dataset(
    raw: Mapping[str, pd.DataFrame], *, anchor_hour: int = 0, start: Any = None, end: Any = None
) -> Dataset:
    """Build the :class:`Dataset`: bars from :func:`build_bars` plus every feature in ``FEATURES``.

    ``raw`` maps raw-table names to frames (what ``candle.data.load_all()`` returns); only
    ``btc_1h`` is required.  Features of an absent source are NaN columns, so the column
    set never depends on which sources exist.  Row ``t`` uses only records available at
    ``t`` under the rules in :mod:`candle.features.availability`; ``end`` builds as if now
    were ``end``.  ``start`` defaults to ``get_settings().history_start``.
    """
    began = time.perf_counter()
    anchor_hour = check_anchor(anchor_hour)
    start_ts = utc_timestamp(get_settings().history_start if start is None else start)
    tables = prepare_raw(raw, end)
    bars, info = assemble_bars(tables, anchor_hour=anchor_hour, start=start_ts, end=end)
    index = bars.index

    columns: dict[str, pd.Series] = bar_features(bars)
    for source, native in _NATIVE.items():
        if source in tables:
            joined = asof_join(native(tables), source, index, _INPUTS.get(source))
            columns.update({name: joined[name] for name in joined.columns})
    columns.update(_cross_features(columns, index))

    unknown = sorted(set(columns) - set(FEATURES))
    if unknown:
        raise RuntimeError(f"features computed but not catalogued in FEATURES: {unknown}")
    nan = np.full(len(index), np.nan)
    block = np.column_stack([np.asarray(columns[n], dtype=float) if n in columns else nan for n in FEATURES])
    features = pd.DataFrame(block, index=index, columns=list(FEATURES))
    bad = ~np.isfinite(block) & ~np.isnan(block)
    if bad.any():  # every transform is guarded; this is a last line of defence, never silent
        cols = [c for c, b in zip(FEATURES, bad.any(axis=0)) if b]
        log.warning("replacing infinities with NaN in features %s", cols)
        features = features.mask(pd.DataFrame(bad, index=index, columns=list(FEATURES)))

    meta = {
        "anchor_hour": anchor_hour,
        "start": start_ts,
        "end": None if end is None else utc_timestamp(end),
        "first_bar": index[0],
        "last_bar": index[-1],
        "sources": sorted(tables),
        "freshness": freshness(tables, index[-1]),
        "dvol_resolution": None if "dvol" not in tables else ("1d" if is_daily(tables["dvol"].index) else "1h"),
        "first_binance_bar": info.first_binance_bar,
        "splice_ratio": info.splice_ratio,
        "n_bitstamp_bars": info.n_bitstamp_bars,
        "n_bitstamp_closes": info.n_bitstamp_closes,
        "n_synthetic_bars": info.n_synthetic_bars,
        "n_partial_bars": info.n_partial_bars,
        "n_var_imputed": info.n_var_imputed,
        "n_rv_rescaled": info.n_rv_rescaled,
        "n_features": features.shape[1],
    }
    log.info(
        "built dataset: %d bars (%s .. %s, anchor %02d:00), %d features, sources %s, %.2fs",
        len(index), index[0], index[-1], anchor_hour, features.shape[1], meta["sources"],
        time.perf_counter() - began,
    )
    return Dataset(bars, features, meta)


def _cross_features(columns: dict[str, pd.Series], index: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """Features combining joined source values with bar features (both causal at each row)."""
    if "drv_dvol" not in columns:
        return {}
    implied = pd.Series(np.asarray(columns["drv_dvol"], dtype=float), index=index)
    realized = pd.Series(np.asarray(columns["vol_rv_30d"], dtype=float), index=index)
    return {
        "drv_ivrv_spread": implied - realized,
        "drv_ivrv_ratio": safe_log(implied) - safe_log(realized),
    }
