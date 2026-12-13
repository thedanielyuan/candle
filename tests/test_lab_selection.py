"""The historical development winners are the only permitted holdout ensemble."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from candle.lab import contest
from scripts import contest as runner

LOCK = Path(contest.__file__).with_name("selection.json")
FROZEN = {
    "1": dict(direction=["regime", "sequence"], risk=["boost", "sequence"], slope=1.019454017023441),
    "4": dict(direction=["regime", "quantile"], risk=["quantile", "boost"], slope=1.0451403507691868),
    "24": dict(direction=["v2", "quantile"], risk=["quantile", "regime"], slope=1.003788709309051),
}


def test_frozen_choices_reproduce_development_rankings():
    assert json.loads(LOCK.read_text()) == FROZEN
    dev = json.loads((Path(__file__).parents[1] / "docs/lab/development.json").read_text())
    for h, selection in FROZEN.items():
        scores = dev[h]["models"]
        eligible = [k for k in scores if k not in ("coin", "persistence", "ensemble")]
        for target, metric in [("direction", "brier"), ("risk", "risk_brier")]:
            assert selection[target] == sorted(eligible, key=lambda k: scores[k][metric][0])[:2]


def test_separate_brier_pairs_and_centered_calibration():
    y = pd.DataFrame({"up": [1., 1., 1., 0.], "pump": 1., "dump": 0.})

    def forecast(p, mean, pump, dump):
        return np.tile([p, mean, -mean, 2 * mean, pump, dump], (4, 1))

    a = {
        "v1": forecast(.75, .01, 1., .8),  # perfect pump, poor paired risk
        "v2": forecast(.70, .03, .3, 0.),
        "regime": forecast(.35, .08, .9, .1),
        "boost": forecast(.2, .1, .8, .2),
    }
    for name in ("coin", "persistence", "ensemble"):
        a[name] = forecast(.75, .4, 1., 0.)
    choice = contest.select(y, a)
    assert choice["direction"] == ["v1", "v2"]
    assert choice["risk"] == ["regime", "boost"]
    assert choice["slope"] == pytest.approx(.25 / .225)
    before = {k: v.copy() for k, v in a.items()}
    expected = np.tile([.75, .02, -.02, .04, .85, .15], (4, 1))
    np.testing.assert_allclose(contest.average(a, choice), expected)
    for name in a:
        np.testing.assert_array_equal(a[name], before[name])


@pytest.mark.parametrize("p,slope", [(.1, 0.), (.5, 0.), (.6, 1.5)])
def test_slope_bounds_and_flat_forecasts(p, slope):
    y = pd.DataFrame([dict(up=1., pump=0., dump=0.)])
    a = np.array([[p, 0., -.1, .1, .1, .1]])
    assert contest.select(y, {"v1": a, "v2": a})["slope"] == slope


def test_holdout_rejects_modified_lock_before_reading_outcomes(tmp_path, monkeypatch):
    altered = json.loads(LOCK.read_text())
    altered["4"]["slope"] = 1.
    (tmp_path / "selection.json").write_text(json.dumps(altered))
    monkeypatch.setattr(sys, "argv", ["contest.py", "test", "--directory", str(tmp_path)])
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: pytest.fail("opened holdout"))
    with pytest.raises(ValueError, match="frozen"):
        runner.main()


def test_holdout_never_reselects_even_with_a_perfect_challenger(tmp_path, monkeypatch):
    lock = tmp_path / "selection.json"
    lock.write_bytes(LOCK.read_bytes())
    monkeypatch.setattr(sys, "argv", ["contest.py", "test", "--directory", str(tmp_path)])
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: pd.DataFrame())
    monkeypatch.setattr(runner, "select", lambda *a: pytest.fail("selected on test labels"))
    monkeypatch.setattr(runner, "compare", lambda *a: {})

    def replay(hourly, partition):
        assert partition == contest.TEST
        for h in (1, 4, 24):
            idx = pd.date_range(partition[0], periods=3, freq=f"{h}h", tz="UTC")
            y = pd.DataFrame(dict(up=1., move=.01, pump=1., dump=0.), index=idx)
            a = {k: np.tile([.4, 0., -.02, .02, .1, .2], (3, 1))
                 for k in contest.REFERENCES + contest.CANDIDATES}
            a["micro"][:] = [1., .01, .01, .01, 1., 0.]
            yield h, y, a

    monkeypatch.setattr(runner, "replay", replay)
    runner.main()
    assert lock.read_bytes() == LOCK.read_bytes()
    results = json.loads((tmp_path / "test.json").read_text())
    for h, selection in FROZEN.items():
        assert results[h]["selection"] == selection
        models = results[h]["models"]
        assert models["micro"]["brier"][0] == 0
        assert models["ensemble"]["brier"][0] == pytest.approx((.5 + .1 * selection["slope"]) ** 2)
        assert models["ensemble"]["risk_brier"][0] == pytest.approx((.9**2 + .2**2) / 2)
