"""Chronos sees nothing after its origin, to the last bit (slow: imports torch, loads weights).

For one train end and three origins, each predicted on its own, the forecast must be
bit-identical on the full dataset, on the dataset with every row after the origin corrupted
(:func:`candle.testing.corrupt_after`) and on the dataset truncated at the origin.  This is
stricter than ``test_tsfm_model.test_real_model_has_no_lookahead``, which predicts origins in
batches and so has to allow for the last float bits (a batch's composition changes them); an
origin predicted alone leaves no room for that.  The audit's check (``a02c_chronos_diag.py``)
did the same on real data.

The model runs in a fresh process, so PyTorch never shares a process with LightGBM (or with
whatever an earlier test loaded), and with ``HF_HUB_OFFLINE=1``: without the weights in the
local Hugging Face cache the test skips instead of downloading them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from candle.models import tsfm

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not tsfm.FORECASTERS, reason="optional packages torch / chronos-forecasting not installed"),
]

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("full", "corrupted", "truncated")

SCRIPT = r"""
import json, sys
import numpy as np
from candle.models.tsfm import ChronosForecaster
from candle.testing import corrupt_after, make_synthetic_dataset

ds = make_synthetic_dataset()
train_end = ds.index[1500]
origins = ds.index[[1500, 1510, 1529]]  # the train end itself, then 10 and 29 days later
try:
    probe = ChronosForecaster()
    probe.fit(ds, train_end).predict(ds, origins[:1])
except OSError as exc:  # the weights are not in the local cache (and this process is offline)
    print(json.dumps({"skip": f"{type(exc).__name__}: {exc}"[:300]}))
    sys.exit(0)
out = {}
for i, t in enumerate(origins):
    for name, d in (("full", ds), ("corrupted", corrupt_after(ds, t)), ("truncated", ds.truncate(t))):
        out[f"{name}_{i}"] = ChronosForecaster().fit(d, train_end).predict(d, origins[i : i + 1]).q
np.savez(sys.argv[1], **out)
print(json.dumps({
    "device": probe.active_device,
    "origins": [str(t) for t in origins],
    "heavy": sorted(m for m in ("lightgbm", "sklearn") if m in sys.modules),
}))
"""


@pytest.fixture(scope="module")
def forecasts(tmp_path_factory):
    out = tmp_path_factory.mktemp("chronos_exact") / "q.npz"
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    proc = subprocess.run([sys.executable, "-c", SCRIPT, str(out)], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=900)  # fmt: skip
    assert proc.returncode == 0, proc.stderr[-4000:]
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    if "skip" in info:
        pytest.skip(f"Chronos weights not available offline ({info['skip']})")
    with np.load(out) as q:
        return info, {k: q[k] for k in q.files}


def test_the_model_process_never_loads_lightgbm(forecasts):
    info, _ = forecasts
    assert info["heavy"] == []


@pytest.mark.parametrize("i", [0, 1, 2])
def test_a_forecast_is_bit_identical_whatever_comes_after_its_origin(forecasts, i):
    info, q = forecasts
    full = q[f"full_{i}"]
    assert full.shape[0] == 1 and np.isfinite(full).all(), f"no forecast at {info['origins'][i]}"
    for name in DATASETS[1:]:
        assert np.array_equal(q[f"{name}_{i}"], full), (
            f"{info['origins'][i]} on {info['device']}: the {name} dataset changes the forecast by up to "
            f"{np.abs(q[f'{name}_{i}'] - full).max():.3g}"
        )
