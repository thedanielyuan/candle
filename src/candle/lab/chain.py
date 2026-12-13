"""Daily BTC activity and exchange flows from immutable, timestamped snapshots."""

from __future__ import annotations

import numpy as np
import pandas as pd

from candle.core import ContractError, check_time_index
from candle.features._ops import safe_div, safe_log
from candle.features.availability import DAY, SOURCES

_DELAY = SOURCES["onchain"].delay
_INPUTS = ("TxCnt", "AdrActCnt", "FeeTotNtv", "FlowInExNtv", "FlowOutExNtv", "SplyCur")
_COLUMNS = (
    "chain_tx_growth_7d",
    "chain_active_growth_7d",
    "chain_fee_btc_per_tx_7d",
    "chain_net_inflow_share_1d",
    "chain_net_inflow_share_7d",
    "chain_flow_imbalance_7d",
)


def features(index: pd.DatetimeIndex, raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Use only snapshots seen between day end and the fixed two-day cutoff.

    The latest-revised 'onchain' cache cannot establish a historical vintage.
    The optional 'onchain_first_seen' archive holds one immutable row per UTC day.
    """
    check_time_index(index.as_unit("ns"))
    table = raw.get("onchain_first_seen")
    if table is None or table.empty or index.empty or "seen_at" not in table:
        return pd.DataFrame(index=index, columns=_COLUMNS, dtype=float)

    check_time_index(table.index.as_unit("ns"), what="onchain_first_seen")
    if not table.index.equals(table.index.normalize()):
        raise ContractError("expected UTC midnight observation days")
    seen = table["seen_at"]
    if not isinstance(seen.dtype, pd.DatetimeTZDtype) or str(seen.dt.tz).upper() != "UTC":
        raise ContractError("expected UTC seen_at timestamps")

    days = index.normalize() - _DELAY
    grid = pd.date_range(days[0] - 13 * DAY, days[-1], freq="D")
    eligible = (seen >= table.index + DAY) & (seen <= table.index + _DELAY)
    daily = table.loc[eligible].reindex(index=grid, columns=_INPUTS).astype(float)
    daily = daily.where(np.isfinite(daily) & (daily >= 0))
    tx, active, fees, inflow, outflow, supply = (daily[c] for c in _INPUTS)

    weekly_tx = tx.rolling(7).sum()
    net = inflow - outflow
    weekly_net = net.rolling(7).sum()
    native = pd.DataFrame({
        _COLUMNS[0]: safe_log(weekly_tx).diff(7),
        _COLUMNS[1]: safe_log(active.rolling(7).sum()).diff(7),
        _COLUMNS[2]: safe_div(fees.rolling(7).sum(), weekly_tx),
        _COLUMNS[3]: safe_div(net, supply),
        _COLUMNS[4]: safe_div(weekly_net, supply),
        _COLUMNS[5]: safe_div(weekly_net, (inflow + outflow).rolling(7).sum()),
    })
    return native.reindex(days).set_axis(index)
