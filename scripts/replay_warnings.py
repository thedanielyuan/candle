"""Offline, matched comparison of the warning model and Candle's path replay."""

import argparse
import json

import numpy as np

from candle import data, intraday, move_watch
from candle.config import get_settings


def compare(hourly, cutoff):
    bars = intraday._bars(hourly, cutoff)
    features = move_watch.predictors(bars)
    scale = intraday._volatility(bars)
    for hours, threshold in intraday.WINDOWS:
        paths = intraday._paths(bars, scale, hours, threshold)
        events, odds = intraday._warning_odds(bars.index, features, paths)
        use = paths.usable & np.isfinite(odds).all(axis=1) & (bars.index.hour % hours == 0)
        previous = np.full_like(odds, np.nan)
        historical = np.full_like(odds, np.nan)
        for index in np.flatnonzero(use):
            pred = intraday._predict(paths, index)
            if pred is not None:
                previous[index], historical[index] = pred.probabilities, pred.baseline
        use &= np.isfinite(previous).all(axis=1)
        if not use.any():
            raise ValueError(f"No matched outcomes at {hours}h")
        yield {
            "hours": hours, "trigger": move_watch.TRIGGER,
            **{name: move_watch.record(bars.index, p, events, use, hours)
               for name, p in (("model", odds), ("previous", previous), ("frequency", historical))},
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", help="Inclusive UTC close, defaults to now")
    args = parser.parse_args()
    print(json.dumps(list(compare(data.load("btc_1h", get_settings()), args.as_of)), indent=2, allow_nan=False))
