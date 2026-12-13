"""Offline perpetual funding signals at UTC bar closes."""

import pandas as pd

from candle.core import check_time_index
from candle.features.availability import SOURCES

_INTERVAL = pd.Timedelta(hours=8)
_DELAY = SOURCES["funding"].delay
_COLUMNS = (
    "perp_funding_bps",
    "perp_funding_1d_bps",
    "perp_funding_dev_7d_bps",
    "perp_funding_negative_share_7d",
)


def features(index: pd.DatetimeIndex, raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Use only settled BTCUSDT funding available at each close, expiring after 8h."""
    check_time_index(index.as_unit("ns"))
    table = raw.get("funding")
    if table is None or table.empty or "funding_rate" not in table or index.empty:
        return pd.DataFrame(index=index, columns=_COLUMNS, dtype=float)

    check_time_index(table.index.as_unit("ns"), what="funding index")
    rates = table.loc[:index[-1] - _DELAY, "funding_rate"].astype(float)
    if rates.empty:
        return pd.DataFrame(index=index, columns=_COLUMNS, dtype=float)

    # Insert explicit holes so windows cannot silently span a missing settlement.
    rates = rates.where(rates.between(-1, 1)).asfreq(_INTERVAL)
    bps = rates * 10_000
    negative = (rates < 0).astype(float).where(rates.notna())
    native = pd.DataFrame({
        _COLUMNS[0]: bps,
        _COLUMNS[1]: bps.rolling(3).sum(),
        _COLUMNS[2]: bps - bps.shift().rolling(21).median(),
        _COLUMNS[3]: negative.rolling(21).mean(),
    })
    native.index += _DELAY
    return native.reindex(index, method="ffill", tolerance=_INTERVAL - _DELAY)
