"""Daily sentiment and attention released by a UTC close, offline."""

import numpy as np
import pandas as pd

from candle.core import ContractError, check_time_index
from candle.features.availability import DAY, SOURCES


def _daily(table, field, days, *, receipts=False):
    grid = pd.date_range(days[0] - 7 * DAY, days[-1], freq="D")
    if table is None or table.empty or field not in table:
        return pd.Series(index=grid, dtype=float)
    check_time_index(table.index.as_unit("ns"), what=field)
    if not table.index.equals(table.index.normalize()):
        raise ContractError(f"{field}: expected observation days at UTC midnight")
    if receipts:
        if "seen_at" not in table:
            return pd.Series(index=grid, dtype=float)
        seen = table["seen_at"]
        if not isinstance(seen.dtype, pd.DatetimeTZDtype) or str(seen.dt.tz).upper() != "UTC":
            raise ContractError("expected UTC seen_at timestamps")
        table = table.loc[(seen >= table.index + DAY) & (seen <= table.index + SOURCES["wiki"].delay)]
    return table[field].reindex(grid).astype(float)


def features(index: pd.DatetimeIndex, raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Use exactly one release day per source. Incomplete weeks stay missing."""
    check_time_index(index.as_unit("ns"))
    out = pd.DataFrame(index=index, columns=[
        "sent_fng", "sent_fng_chg_1d", "sent_fng_chg_7d", "sent_wiki_dev_7d",
    ], dtype=float)
    if index.empty:
        return out

    # Follow the Alternative.me adapter's fixed-publication assumption.
    days = (index - SOURCES["fng"].delay).normalize()
    score = _daily(raw.get("fng"), "value", days)
    score = score.where(score.between(0, 100)) / 100
    change = score.diff()
    out["sent_fng"] = score.reindex(days).to_numpy()
    out["sent_fng_chg_1d"] = change.reindex(days).to_numpy()
    out["sent_fng_chg_7d"] = change.rolling(7).sum().reindex(days).to_numpy()

    # Only first receipts of completed daily counts qualify.
    days = (index - SOURCES["wiki"].delay).normalize()
    views = _daily(raw.get("wiki_first_seen"), "views", days, receipts=True)
    log_views = np.log(views.where(np.isfinite(views) & (views > 0)))
    deviation = log_views - log_views.shift().rolling(7).median()
    out["sent_wiki_dev_7d"] = deviation.reindex(days).to_numpy()
    return out
