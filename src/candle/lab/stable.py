"""Daily stablecoin supply changes from immutable observations of completed days."""

import numpy as np
import pandas as pd

from candle.core import ContractError, check_time_index
from candle.features._ops import finite, safe_log
from candle.features.availability import DAY

_COLUMNS = (
    "stable_growth_1d",
    "stable_growth_7d",
    "stable_growth_30d",
    "stable_acceleration_7d",
    "stable_expansion_share_7d",
)


def features(index: pd.DatetimeIndex, raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Use the first completed-day snapshot received by the next UTC midnight.

    A day stamped D enters at D + 48h. The ordinary stablecoins cache lacks
    archived receipt times and is ineligible even if a lag is imposed.
    """
    check_time_index(index.as_unit("ns"))
    table = raw.get("stablecoins_first_seen")
    if index.empty or table is None or not {"total_usd", "seen_at"} <= set(table.columns) or table.empty:
        return pd.DataFrame(index=index, columns=_COLUMNS, dtype=float)

    check_time_index(table.index.as_unit("ns"), what="stablecoins_first_seen")
    if not table.index.equals(table.index.normalize()):
        raise ContractError("expected UTC midnight observation days")
    seen = table["seen_at"]
    if not isinstance(seen.dtype, pd.DatetimeTZDtype) or str(seen.dt.tz).upper() != "UTC":
        raise ContractError("expected UTC seen_at timestamps")

    days = index.normalize() - 2 * DAY
    grid = pd.date_range(days[0] - 30 * DAY, days[-1], freq="D")
    eligible = (seen >= table.index + DAY) & (seen <= table.index + 2 * DAY)
    supply = table.loc[eligible, "total_usd"].reindex(grid).astype(float)
    # Summing consecutive log changes requires every day inside each window.
    growth = safe_log(finite(supply)).diff()
    weekly = growth.rolling(7).sum()
    expanding = (growth > 0).astype(float).where(growth.notna())
    daily = pd.DataFrame({
        _COLUMNS[0]: growth,
        _COLUMNS[1]: weekly,
        _COLUMNS[2]: growth.rolling(30).sum(),
        _COLUMNS[3]: weekly.diff(7),
        _COLUMNS[4]: expanding.rolling(7).mean(),
    })
    return daily.reindex(days).set_axis(index)
