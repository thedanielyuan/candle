"""Deterministic hourly calendar features at the UTC forecast origin."""

import numpy as np
import pandas as pd

# First BTCUSDT perpetual settlement per candle.data.sources.binance.
_FIRST_FUNDING = pd.Timestamp("2019-09-10 08:00Z")


def _weekday_share(index: pd.DatetimeIndex, zone: str, start: float, end: float) -> np.ndarray:
    """Fraction of the next hour inside a local weekday window, ignoring holidays."""
    local = index.tz_convert(zone)
    hour = local.hour.to_numpy()
    overlap = np.minimum(hour + 1, end) - np.maximum(hour, start)
    return np.where(local.day_of_week < 5, overlap.clip(min=0), 0.0)


def features(bars: pd.DataFrame) -> pd.DataFrame:
    """Calendar values at each close, including rows with missing market observations."""
    t = bars.index.tz_convert("UTC")
    daily = 2 * np.pi * t.hour / 24
    weekly = 2 * np.pi * (t.day_of_week + t.hour / 24) / 7
    return pd.DataFrame(
        {
            "sess_hour_sin": np.sin(daily),
            "sess_hour_cos": np.cos(daily),
            "sess_week_sin": np.sin(weekly),
            "sess_week_cos": np.cos(weekly),
            "sess_weekend": t.day_of_week >= 5,
            "sess_tokyo": _weekday_share(t, "Asia/Tokyo", 9, 17),
            "sess_london": _weekday_share(t, "Europe/London", 8, 16.5),
            "sess_new_york": _weekday_share(t, "America/New_York", 9.5, 16),
            "sess_funding_now": (t >= _FIRST_FUNDING) & (t.hour % 8 == 0),
            "sess_funding_next": (t + pd.Timedelta(hours=1) >= _FIRST_FUNDING) & (t.hour % 8 == 7),
        },
        index=bars.index,
        dtype=float,
    )
