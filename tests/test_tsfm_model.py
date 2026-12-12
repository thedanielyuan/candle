"""Tests of the Chronos forecaster against the real model (slow: imports torch, loads weights).

Run with ``uv run pytest tests/test_tsfm_*.py -m slow -s`` (``-s`` shows the timings).  The
first run downloads the default checkpoint from Hugging Face, anonymously, into the HF cache.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from candle.models import tsfm
from candle.models.tsfm import ChronosForecaster
from candle.testing import assert_forecast_contract, assert_no_lookahead

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not tsfm.FORECASTERS, reason="optional packages torch / chronos-forecasting not installed"),
]

ROOT = Path(__file__).resolve().parents[1]
#: The backtest asks for about this many origins, in blocks of 30, and should take well under 15 minutes.
BACKTEST_ORIGINS = 4000
BLOCK = 30
BUDGET_SECONDS = 15 * 60


def test_real_model_has_no_lookahead(synth_ds):
    # batches of different composition may differ in the last float bits
    assert_no_lookahead(tsfm.FORECASTERS["chronos"], synth_ds, rtol=1e-3, atol=1e-5)


def test_real_model_satisfies_the_forecast_contract(synth_ds):
    origins = synth_ds.index[1500:1560]
    fs = ChronosForecaster().fit(synth_ds, origins[0]).predict(synth_ds, origins)
    assert_forecast_contract(fs, origins)


def test_real_model_timing_and_determinism_across_processes(synth_ds, tmp_path):
    """Time a 30-origin block three ways and check a fresh process reproduces the forecasts.

    * fresh process: import torch + load the checkpoint + predict (worst case per block)
    * new instance in a warm process: load + predict (a runner that unpickles per block)
    * warm: predict only (a runner that reuses the instance)
    """
    origins = synth_ds.index[1000 : 1000 + BLOCK]
    out = tmp_path / "q.npy"
    script = f"""
import json, time
import numpy as np
from candle.models.tsfm import ChronosForecaster
from candle.testing import make_synthetic_dataset
ds = make_synthetic_dataset()
f = ChronosForecaster()
t0 = time.perf_counter()
fs = f.fit(ds, ds.index[1000]).predict(ds, ds.index[1000:{1000 + BLOCK}])
seconds = time.perf_counter() - t0
np.save({str(out)!r}, fs.q)
print(json.dumps({{"seconds": seconds, "device": f.active_device}}))
"""
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr
    fresh = json.loads(proc.stdout.strip().splitlines()[-1])

    ChronosForecaster().predict(synth_ds, origins)  # make sure torch and the weights are warm in this process
    f = ChronosForecaster()
    t0 = time.perf_counter()
    here = f.fit(synth_ds, origins[0]).predict(synth_ds, origins)
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    f.predict(synth_ds, synth_ds.index[1000 + BLOCK : 1000 + 2 * BLOCK])
    warm = time.perf_counter() - t0

    np.testing.assert_allclose(np.load(out), here.q, rtol=1e-3, atol=1e-5, err_msg="a fresh process disagrees")
    blocks = BACKTEST_ORIGINS / BLOCK
    print(
        f"\nchronos {f.checkpoint} (context {f.context_length}, {f.representation}) on {f.active_device}, "
        f"{f.num_threads} thread(s): 30-origin predict {fresh['seconds']:.2f}s in a fresh process, "
        f"{cold:.2f}s with load, {warm:.2f}s warm.  Projected for {BACKTEST_ORIGINS} origins: "
        f"{blocks * warm / 60:.1f} min warm, {blocks * cold / 60:.1f} min reloading per block, "
        f"{blocks * fresh['seconds'] / 60:.1f} min with a fresh process per block."
    )
    assert fresh["device"] == f.active_device
    assert blocks * cold < BUDGET_SECONDS


ASYNC_LOAD_SWITCH = "HF_DEACTIVATE_ASYNC_LOAD"
#: What a model process changes in its environment for good, by design: candle's loader turns
#: Hugging Face telemetry off (``setdefault``) and torch records its inductor cache directory.
EXPECTED_ENV_CHANGES = {"HF_HUB_DISABLE_TELEMETRY", "TORCHINDUCTOR_CACHE_DIR"}

NO_THREADS_SCRIPT = f"""
import json, os, sys, threading
from candle.models.tsfm import ChronosForecaster
from candle.testing import make_synthetic_dataset
ds = make_synthetic_dataset()
env = dict(os.environ)
started = []
real_start = threading.Thread.start
def recording_start(self, *args, **kwargs):
    started.append(self.name)
    return real_start(self, *args, **kwargs)
threading.Thread.start = recording_start
f = ChronosForecaster()
try:
    f.fit(ds, ds.index[1000]).predict(ds, ds.index[1000:{1000 + BLOCK}])
except OSError as exc:  # the weights are not in the local cache (and this process is offline)
    print(json.dumps({{"skip": f"{{type(exc).__name__}}: {{exc}}"[:300]}}))
    sys.exit(0)
finally:
    threading.Thread.start = real_start
print(json.dumps({{
    "device": f.active_device,
    "started": started,
    "switch": os.environ.get({ASYNC_LOAD_SWITCH!r}),
    "env_changed": sorted(k for k in env.keys() | os.environ.keys() if env.get(k) != os.environ.get(k)),
}}))
"""


@pytest.mark.parametrize("switch", [None, "0"], ids=["unset", "caller-set-0"])
def test_real_model_loads_without_starting_a_thread(switch):
    """transformers' thread-pool weight loading deadlocked about one fresh process in 300 (see the loader)."""
    env = {k: v for k, v in os.environ.items() if k != ASYNC_LOAD_SWITCH}
    env["HF_HUB_OFFLINE"] = "1"
    if switch is not None:
        env[ASYNC_LOAD_SWITCH] = switch
    proc = subprocess.run([sys.executable, "-c", NO_THREADS_SCRIPT], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=120)  # fmt: skip
    assert proc.returncode == 0, proc.stderr[-4000:]
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    if "skip" in info:
        pytest.skip(f"Chronos weights not available offline ({info['skip']})")
    assert info["started"] == [], f"loading and predicting on {info['device']} started threads: {info['started']}"
    assert info["switch"] == switch, f"{ASYNC_LOAD_SWITCH} leaked out of the loader"
    assert set(info["env_changed"]) <= EXPECTED_ENV_CHANGES, info["env_changed"]
