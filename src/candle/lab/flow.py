"""Spot taker flow measured at each hourly close."""

from __future__ import annotations

import numpy as np
import pandas as pd


def features(bars: pd.DataFrame) -> pd.DataFrame:
    """Use completed UTC bars, with an explicit NaN row for each missing hour."""
    index = bars.index
    if (
        not isinstance(index, pd.DatetimeIndex)
        or str(index.tz).upper() != "UTC"
        or not index.equals(index.floor("h"))
        or ((index[1:] - index[:-1]) != pd.Timedelta(hours=1)).any()
    ):
        raise ValueError("Expected a contiguous UTC hourly close index")

    names = ["open", "high", "low", "close", "volume", "taker_buy_volume"]
    data = bars[names].astype(float)
    o, high, low, close, volume, buy = (data[k] for k in names)
    valid = (
        np.isfinite(data).all(axis=1)
        & (low > 0) & o.between(low, high) & close.between(low, high)
        & (volume > 0) & buy.between(0, volume)
    )
    volume = volume.where(valid)
    delta = buy - (volume - buy)
    imbalance = delta / volume
    out = {"flow_imbalance_1h": imbalance}
    for hours in (4, 24):
        out[f"flow_imbalance_{hours}h"] = (
            delta.rolling(hours).sum() / volume.rolling(hours).sum()
        )

    # Distinguish repeated pressure from a single unusually large trade hour.
    out["flow_persistence_6h"] = np.sign(delta).rolling(6).mean()
    out["flow_gross_24h"] = delta.abs().rolling(24).sum() / volume.rolling(24).sum()

    # How far did the close retreat from the extreme on the aggressors' side?
    span = (high - low).where(valid & (high > low))
    retreat = (high - close).where(delta >= 0, close - low)
    absorption = imbalance * (retreat / span)
    out["flow_absorption_1h"] = absorption
    out["flow_absorption_4h"] = absorption.rolling(4).mean()

    # Use the preceding day to put signed volume and price response on similar scales.
    body = np.log(close.where(valid) / o.where(valid))
    effort_scale = delta.abs().shift(1).rolling(24).mean()
    impact_scale = body.abs().shift(1).rolling(24).mean()
    effort = delta / effort_scale.where(effort_scale > 0)
    impact = body / impact_scale.where(impact_scale > 0)
    out["flow_effort_1h"] = effort
    out["flow_excess_effort_1h"] = effort - impact
    return pd.DataFrame(out, index=index, dtype=float).replace([np.inf, -np.inf], np.nan)
