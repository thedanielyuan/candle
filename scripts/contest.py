"""Development makes the lock file. Testing requires a previously frozen lock."""
import argparse
import json
from pathlib import Path

import pandas as pd

from candle.lab.contest import DEV, TEST, average, replay, select
from candle.lab.metrics import score
from candle.lab.challenge import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "test"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/btc_1h.parquet"))
    parser.add_argument("--directory", type=Path, default=Path("reports/contest"))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    dev = args.stage == "development"
    lock = args.directory / "selection.json"
    selections = {} if dev else json.loads(lock.read_text())
    frozen = Path(__file__).resolve().parents[1] / "src/candle/lab/selection.json"
    if not dev and selections != json.loads(frozen.read_text()):
        raise ValueError("Replayed development selection differs from the frozen ensemble")
    begin, end = DEV if dev else TEST
    # Open-indexed bars. Read only rows needed by this stage.
    cutoff = pd.Timestamp(end, tz="UTC") - pd.Timedelta(hours=1)
    hourly = pd.read_parquet(args.raw, filters=[("time", "<", cutoff)])
    results = {}
    for h, y, predictions in replay(hourly, (begin, end)):
        key = str(h)
        if dev:
            selections[key] = select(y, predictions)
        predictions["ensemble"] = average(predictions, selections[key])
        scores = {k: score(y, a) for k, a in predictions.items()}
        results[key] = {"models": scores, "selection": selections[key],
                        "nonflat": int(y.move.ne(0).sum()), "start": y.index[0].isoformat(),
                        "end": y.index[-1].isoformat()}
        if not dev:
            results[key]["challenge"] = compare(y, predictions)
        print(h, len(y), selections[key], scores["ensemble"]["accuracy"], flush=True)
    if dev:
        lock.write_text(json.dumps(selections, indent=2, allow_nan=False)+"\n")
    path = args.directory / (args.stage+".json")
    path.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
