"""Offline cross-asset returns aligned to UTC decision closes."""

import numpy as np
import pandas as pd

from candle.core import ContractError, check_time_index
from candle.features.availability import DAY, HOUR, delay_of

_INDICES = ("spx", "nasdaq", "vix", "us10y")
_FUTURES = ("dxy", "gold")
_MAX_GAP = 4 * DAY


def _session_change(index: pd.DatetimeIndex, raw: dict[str, pd.DataFrame], symbol: str) -> pd.Series:
    # The ordinary cache can replace futures settlements after publication.
    source = "macro_first_seen" if symbol in _FUTURES else "macro"
    table = raw.get(source)
    missing = pd.Series(index=index, dtype=float)
    if table is None or table.empty or symbol not in table:
        return missing
    check_time_index(table.index.as_unit("ns"), what=source)
    if not table.index.equals(table.index.normalize()) or (table.index.weekday >= 5).any():
        raise ContractError("expected weekday session dates at UTC midnight")

    delay = delay_of("macro", table.index, symbol)
    table = table.loc[:index[-1] - delay]
    price = table[symbol].astype(float).dropna()
    if price.empty:
        return missing
    price = price.where(np.isfinite(price) & (price > 0))
    if symbol in _FUTURES:
        key = f"{symbol}_seen_at"
        if key not in table:
            return missing
        seen = table.loc[price.index, key]
        if not isinstance(seen.dtype, pd.DatetimeTZDtype) or str(seen.dt.tz).upper() != "UTC":
            raise ContractError(f"expected UTC {key} timestamps")
        price = price.where((seen >= price.index + DAY) & (seen <= price.index + delay))

    # Respect each market's own calendar. Break returns across long closures.
    delta = price.diff() * 100 if symbol == "us10y" else np.log(price).diff()
    delta = delta.where(price.index.to_series().diff() <= _MAX_GAP)
    delta.index = delta.index + delay
    return delta.reindex(index, method="ffill", tolerance=_MAX_GAP)


def features(index: pd.DatetimeIndex, raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Session log changes, 10Y yield changes in bp and hourly ETH log returns."""
    check_time_index(index.as_unit("ns"))
    columns = {
        ("macro_us10y_bp" if symbol == "us10y" else f"macro_{symbol}_ret"):
        _session_change(index, raw, symbol) if len(index) else np.nan
        for symbol in _INDICES + _FUTURES
    }
    out = pd.DataFrame(columns, index=index, dtype=float)
    out["macro_eth_ret_1h"] = np.nan
    eth = raw.get("eth_1h")
    if len(index) and eth is not None and not eth.empty and "close" in eth:
        check_time_index(eth.index.as_unit("ns"), what="eth_1h")
        price = eth.loc[:index[-1] - HOUR, "close"].astype(float)
        log_price = np.log(price.where(np.isfinite(price) & (price > 0)))
        out["macro_eth_ret_1h"] = (
            log_price.reindex(index - HOUR).to_numpy() - log_price.reindex(index - 2 * HOUR).to_numpy()
        )
    return out
