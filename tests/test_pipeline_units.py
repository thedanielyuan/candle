"""Pipeline building blocks: roles, model selection, fingerprints, datasets, indicators, freshness."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from candle import pipeline
from candle.config import Settings
from candle.core import BASELINES, CHALLENGERS, HORIZONS
from candle.models import get_registry, member_names
from candle.pipeline import PipelineError

from .helpers_features import make_raw_tables
from .helpers_pipeline import SYNTH_NOW, write_raw_cache


@pytest.fixture(scope="module")
def raw():
    return make_raw_tables(now=SYNTH_NOW)


def test_roles_follow_the_review_decisions():
    assert pipeline.role_of("final") == "final"
    assert pipeline.role_of("ens_equal") == pipeline.role_of("ens_weighted") == "ensemble"
    assert all(pipeline.role_of(b) == "benchmark" for b in BASELINES)
    assert all(pipeline.role_of(c) == "challenger" for c in CHALLENGERS)
    assert all(pipeline.role_of(m) == "member" for m in ("garch", "har", "gbm_vol", "gbm_q"))


def test_model_selection_always_keeps_the_benchmarks_and_needs_a_member():
    registry = get_registry(include_optional=False)
    chosen = pipeline.select_factories(["garch"], tsfm=False, registry=registry)
    assert list(chosen) == [n for n in registry if n in {"rw_hist", "rw_ewma", "garch"}]
    with pytest.raises(PipelineError, match="unknown model.*nope"):
        pipeline.select_factories(["garch", "nope"], tsfm=False, registry=registry)
    with pytest.raises(PipelineError, match="ensemble member"):
        pipeline.select_factories(["gbm_ridge"], tsfm=False, registry=registry)


def test_no_tsfm_drops_chronos_and_members_are_the_four_volatility_models():
    full = get_registry(include_optional=True)
    chosen = pipeline.select_factories(None, tsfm=False, registry=full)
    assert "chronos" not in chosen
    assert member_names(chosen) == ["garch", "har", "gbm_vol", "gbm_q"]


def _package_copy(tmp_path: Path) -> tuple[Path, Path]:
    """A copy of every file the fingerprint reads, laid out as in the package."""
    pkg = Path(pipeline.__file__).resolve().parent
    copy = tmp_path / "candle"
    (copy / "models").mkdir(parents=True)
    (copy / "backtest").mkdir()
    shutil.copy(pkg / "core.py", copy / "core.py")
    for f in (pkg / "models").glob("*.py"):
        shutil.copy(f, copy / "models" / f.name)
    for name in ("engine.py", "_engine_worker.py"):
        shutil.copy(pkg / "backtest" / name, copy / "backtest" / name)
    return pkg, copy


def test_code_fingerprint_covers_core_every_model_file_and_the_engine(tmp_path):
    pkg, copy = _package_copy(tmp_path)
    base = pipeline.code_fingerprint(copy)
    assert base == pipeline.code_fingerprint(pkg) == pipeline.code_fingerprint()
    for rel in ("models/stat.py", "core.py", "backtest/engine.py", "backtest/_engine_worker.py"):
        original = (pkg / rel).read_text()
        (copy / rel).write_text(original + "\n# changed\n")
        assert pipeline.code_fingerprint(copy) != base, rel
        (copy / rel).write_text(original)
        assert pipeline.code_fingerprint(copy) == base, rel
    (copy / "backtest" / "metrics.py").write_text("X = 1\n")  # scoring is not part of the cached blocks
    assert pipeline.code_fingerprint(copy) == base
    (copy / "models" / "new_model.py").write_text("X = 1\n")
    assert pipeline.code_fingerprint(copy) != base


def test_code_fingerprint_covers_the_forecasting_library_versions(tmp_path):
    _, copy = _package_copy(tmp_path)
    versions = pipeline.library_versions()
    assert set(pipeline.FINGERPRINT_LIBRARIES) <= set(versions)
    assert set(pipeline.FINGERPRINT_LIBRARIES) == {
        "numpy", "pandas", "scipy", "statsmodels", "arch", "lightgbm", "scikit-learn", "torch",
        "chronos-forecasting", "transformers",
    }
    base = pipeline.code_fingerprint(copy, versions=versions)
    assert base == pipeline.code_fingerprint(copy)  # the installed versions by default
    for name in pipeline.FINGERPRINT_LIBRARIES:
        assert pipeline.code_fingerprint(copy, versions={**versions, name: "0.0.0-other"}) != base, name
    absent = pipeline.code_fingerprint(copy, versions={**versions, "torch": None})
    assert absent != base
    assert absent == pipeline.code_fingerprint(copy, versions={k: v for k, v in versions.items() if k != "torch"})
    for name in ("candle", "python", "pyarrow"):  # not forecasting code
        assert pipeline.code_fingerprint(copy, versions={**versions, name: "other"}) == base, name


def test_library_versions_imports_nothing():
    import subprocess
    import sys

    code = ("import sys; from candle import pipeline; before = set(sys.modules); pipeline.library_versions(); "
            "pipeline.code_fingerprint(); new = set(sys.modules) - before; "
            "heavy = [m for m in new if m.split('.')[0] in ('torch', 'lightgbm', 'transformers', 'chronos', "
            "'sklearn', 'arch', 'statsmodels')]; print(heavy)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# --------------------------------------------------------------------------------------
# removing stale block-cache folders
# --------------------------------------------------------------------------------------

CURRENT, OLD = "c" * 64, "0" * 64


def _key_dir(root: Path, model: str, digest: str, manifest: object | None, payload: bytes = b"x" * 100) -> Path:
    d = root / model / digest
    d.mkdir(parents=True)
    if manifest is not None:
        (d / "manifest.json").write_text(manifest if isinstance(manifest, str) else json.dumps(manifest))
    (d / "block_00000.parquet").write_bytes(payload)
    return d


def _manifest(data_key: str, model: str = "garch") -> dict:
    return {"data_key": data_key, "format": 1, "model": model, "refit_every": 30,
            "start": "2016-01-01T00:00:00+00:00", "version": "1"}


def test_pruning_removes_exactly_the_key_folders_made_with_another_fingerprint(tmp_path):
    root = tmp_path / "artifacts" / "backtest"
    keep = _key_dir(root, "garch", "a" * 16, _manifest(CURRENT))
    stale = _key_dir(root, "garch", "b" * 16, _manifest(OLD), payload=b"y" * 1000)
    stale_other_model = _key_dir(root, "har", "c" * 16, _manifest(OLD, "har"), payload=b"z" * 500)
    dirs, size = pipeline.prune_block_cache(root, CURRENT)
    assert (dirs, size) == (2, (1000 + len(json.dumps(_manifest(OLD)))) + (500 + len(json.dumps(_manifest(OLD, "har")))))
    assert keep.is_dir() and (keep / "block_00000.parquet").is_file()
    assert not stale.exists() and not stale_other_model.exists()
    assert (root / "garch").is_dir() and (root / "har").is_dir()


@pytest.mark.parametrize(
    "manifest",
    [None, "{not json", json.dumps(["data_key", OLD]), json.dumps({"model": "garch"}), json.dumps({"data_key": 7})],
    ids=["missing", "unreadable", "not-an-object", "no-data-key", "data-key-not-text"],
)
def test_pruning_never_removes_a_folder_without_a_readable_manifest(tmp_path, manifest):
    root = tmp_path / "backtest"
    d = _key_dir(root, "garch", "d" * 16, manifest)
    assert pipeline.prune_block_cache(root, CURRENT) == (0, 0)
    assert (d / "block_00000.parquet").is_file()


def test_pruning_never_reaches_outside_the_cache_folder(tmp_path):
    root = tmp_path / "artifacts" / "backtest"
    root.mkdir(parents=True)
    outside = _key_dir(tmp_path / "elsewhere", "garch", "e" * 16, _manifest(OLD))
    (root / "linked_model").symlink_to(tmp_path / "elsewhere" / "garch", target_is_directory=True)
    (root / "garch").mkdir()
    (root / "garch" / ("f" * 16)).symlink_to(outside, target_is_directory=True)
    (root / "garch" / "stray.json").write_text(json.dumps(_manifest(OLD)))
    runs = _key_dir(tmp_path / "artifacts" / "runs", "x", "y", _manifest(OLD))  # a sibling of the cache
    assert pipeline.prune_block_cache(root, CURRENT) == (0, 0)
    assert (outside / "manifest.json").is_file() and (runs / "manifest.json").is_file()
    assert (root / "garch" / "stray.json").is_file()
    assert pipeline.prune_block_cache(tmp_path / "no_cache_yet", CURRENT) == (0, 0)


# --------------------------------------------------------------------------------------
# a saved run is out of date when the ensemble configuration changed
# --------------------------------------------------------------------------------------


def test_a_run_saved_with_another_ensemble_configuration_is_out_of_date(raw, tmp_path):
    from candle.backtest.ensemble import EnsembleConfig

    settings = Settings(home=tmp_path)
    ds = pipeline.midnight_dataset(raw, settings)
    factories = pipeline.select_factories(["garch"], tsfm=False, registry=get_registry(include_optional=False))
    meta = {
        "code_fingerprint": pipeline.code_fingerprint(),
        "config": {"models": list(factories), "refit_every": settings.refit_every,
                   "start": pipeline._iso(settings.backtest_start)},
        "dataset": {"digest": pipeline.dataset_digest(ds)},
        "ensemble_config": json.loads(json.dumps(EnsembleConfig().to_dict())),
    }

    def up_to_date(m):
        run = pipeline.SavedRun("r", tmp_path, m, {}, None)
        return pipeline._is_up_to_date(run, ds, factories, None, settings)

    assert up_to_date(meta)
    prior = meta["ensemble_config"]["calib_prior_n"]
    other = {**meta, "ensemble_config": {**meta["ensemble_config"], "calib_prior_n": prior + 1.0}}
    assert not up_to_date(other)
    assert not up_to_date({k: v for k, v in meta.items() if k != "ensemble_config"})


# --------------------------------------------------------------------------------------
# the median against no change, and the verdict lines
# --------------------------------------------------------------------------------------


def test_median_vs_no_change_is_a_diebold_mariano_test_on_the_scored_origins(raw):
    from candle.backtest.metrics import diebold_mariano
    from candle.core import ForecastSet, QUANTILE_LEVELS, level_index
    from scipy.special import ndtri

    ds = pipeline.midnight_dataset(raw, Settings(home=Path("/nonexistent")))
    origins = ds.index[-700:]
    rng = np.random.default_rng(1)
    mu = rng.normal(0.0, 0.004, len(origins))
    q = np.stack([[m * h + 0.03 * np.sqrt(h) * ndtri(QUANTILE_LEVELS) for h in HORIZONS] for m in mu])
    q[:20] = np.nan  # no forecast at the first origins
    fs = ForecastSet("final", origins, q)
    out = pipeline.median_vs_no_change(fs, ds)
    assert set(out) == {str(h) for h in HORIZONS}
    for h in HORIZONS:
        y = ds.target(h).reindex(origins).to_numpy()
        ok = np.isfinite(y) & np.isfinite(q[:, HORIZONS.index(h), 0])
        med = q[ok, HORIZONS.index(h), level_index(0.5)]
        _, p = diebold_mariano(np.abs(y[ok] - med) - np.abs(y[ok]), h)
        row = out[str(h)]
        assert row["n"] == ok.sum() == len(origins) - 20 - h
        assert row["median_mae"] == pytest.approx(np.abs(y[ok] - med).mean())
        assert row["no_change_mae"] == pytest.approx(np.abs(y[ok]).mean())
        assert row["p_value"] == pytest.approx(p)
    short = pipeline.median_vs_no_change(ForecastSet("final", origins[-100:], q[-100:]), ds)
    assert short["1"]["p_value"] is None  # too few origins for the test


def _headline(days, s1, p1, s2, p2):
    return {"days": days, "crps_skill_vs_rw_ewma": s1, "p_value_vs_rw_ewma": p1,
            "crps_skill_vs_rw_hist": s2, "p_value_vs_rw_hist": p2, "coverage_80": 0.79, "coverage_95": 0.95}


#: The final forecast's skill in the first real backtest (run 81eb37).
REAL_HEADLINE = [
    _headline(1, 0.0100, 2e-6, 0.0341, 1e-9),
    _headline(7, 0.0131, 0.0026, 0.0228, 0.0020),
    _headline(30, 0.0228, 0.0129, 0.0121, 0.3330),
]


def test_skill_lines_follow_the_verdict_rule():
    lines = [pipeline.skill_line(r) for r in REAL_HEADLINE]
    assert lines == [
        "1 day: final's CRPS shows a small but clear edge: +1.0% vs rw_ewma (p<0.001), +3.4% vs rw_hist "
        "(p<0.001); its 80% ranges held 79.0% and its 95% ranges 95.0% of the time.",
        "7 days: final's CRPS shows a small edge, on modest evidence: +1.3% vs rw_ewma (p=0.003), +2.3% vs "
        "rw_hist (p=0.002); its 80% ranges held 79.0% and its 95% ranges 95.0% of the time.",
        "30 days: final's CRPS shows no demonstrable edge (it cannot be told apart from rw_hist): +2.3% vs "
        "rw_ewma (p=0.01), +1.2% vs rw_hist (p=0.33); its 80% ranges held 79.0% and its 95% ranges 95.0% of the "
        "time.",
    ]
    assert "clear" not in " ".join(lines[1:]) and "real" not in " ".join(lines)


def test_the_live_dataset_ends_at_the_newest_complete_hourly_bar(raw):
    settings = Settings(home=Path("/nonexistent"))
    newest = pipeline.newest_hourly_close(raw)
    assert newest == pd.Timestamp(SYNTH_NOW, tz="UTC")  # bar opened 02:00 closes at 03:00
    ds_live = pipeline.live_dataset(raw, settings)
    assert ds_live.index[-1] == newest and ds_live.meta["anchor_hour"] == 3
    ds_mid = pipeline.midnight_dataset(raw, settings)
    assert ds_mid.meta["anchor_hour"] == 0 and ds_mid.index[-1] == pd.Timestamp("2021-01-01", tz="UTC")
    assert ds_live.close.iloc[-1] == raw["btc_1h"]["close"].iloc[-1]


def test_dataset_digest_changes_with_any_value(raw):
    settings = Settings(home=Path("/nonexistent"))
    ds = pipeline.midnight_dataset(raw, settings)
    d0 = pipeline.dataset_digest(ds)
    assert d0 == pipeline.dataset_digest(pipeline.midnight_dataset(raw, settings))
    feats = ds.features.copy()
    feats.iloc[500, 3] = feats.iloc[500, 3] + 1e-9 if np.isfinite(feats.iloc[500, 3]) else 1.0
    from candle.core import Dataset

    assert pipeline.dataset_digest(Dataset(ds.bars, feats, ds.meta)) != d0
    assert pipeline.dataset_digest(ds.truncate(ds.index[-2])) != d0


def test_indicators_come_from_the_live_row_with_percentiles_against_midnight_history(raw):
    settings = Settings(home=Path("/nonexistent"))
    ds_mid = pipeline.midnight_dataset(raw, settings)
    ds_live = pipeline.live_dataset(raw, settings)
    rows = pipeline.indicators(ds_live, ds_mid)
    by_name = {r["name"]: r for r in rows}
    assert {"Price change, 30 days", "Realized volatility, 30 days", "Fear & Greed index"} <= set(by_name)
    rv = by_name["Realized volatility, 30 days"]
    live_value = ds_live.features["vol_rv_30d"].iloc[-1]
    hist = ds_mid.features["vol_rv_30d"].dropna()
    assert rv["value"] == pytest.approx(live_value)
    assert rv["percentile"] == pytest.approx(float((hist < live_value).mean()))
    assert rv["since"] == hist.index[0].strftime("%Y-%m-%dT%H:%M:%SZ")
    ret = by_name["Price change, 30 days"]
    assert ret["value"] == pytest.approx(np.expm1(ds_live.features["px_ret_30d"].iloc[-1]))
    fng = by_name["Fear & Greed index"]
    assert fng["value"] == pytest.approx(100 * ds_live.features["sent_fng"].iloc[-1])
    funding = by_name["Funding rate, 7-day mean, per year"]  # 8-hourly rate, three a day
    assert funding["value"] == pytest.approx(1095 * ds_live.features["drv_funding_7d"].iloc[-1])
    for r in rows:
        assert r["kind"] in ("percent", "signed_percent", "usd", "number") and r["meaning"]


def test_freshness_refuses_missing_or_stale_hourly_data(tmp_path):
    settings = Settings(home=tmp_path)
    with pytest.raises(PipelineError, match="candle update"):
        pipeline.check_hourly_data(settings, now=pd.Timestamp(SYNTH_NOW, tz="UTC"))
    write_raw_cache(tmp_path)
    pipeline.check_hourly_data(settings, now=pd.Timestamp(SYNTH_NOW, tz="UTC") + pd.Timedelta(minutes=30))
    with pytest.raises(PipelineError, match="hours old"):
        pipeline.check_hourly_data(settings, now=pd.Timestamp(SYNTH_NOW, tz="UTC") + pd.Timedelta(hours=6))


def test_a_failed_hourly_update_from_an_unreachable_exchange_advises_a_full_rebuild(tmp_path):
    settings = Settings(home=tmp_path)
    write_raw_cache(tmp_path)
    from candle.data import UpdateResult

    failed = UpdateResult("btc_1h", False, 0, 100, None, None, 1.0, "binance: unreachable [GET https://x] (ConnectError)")
    with pytest.raises(PipelineError, match="candle update --full"):
        pipeline.check_hourly_data(
            settings, now=pd.Timestamp(SYNTH_NOW, tz="UTC") + pd.Timedelta(hours=6), update={"btc_1h": failed}
        )


def test_report_sources_show_the_close_of_the_newest_hourly_bar(tmp_path):
    write_raw_cache(tmp_path)
    now = pd.Timestamp(SYNTH_NOW, tz="UTC") + pd.Timedelta(minutes=10)
    rows = {r["name"]: r for r in pipeline._report_sources(Settings(home=tmp_path), now)}
    hourly = rows[pipeline.SOURCE_LABELS["btc_1h"]]
    assert hourly["last_time"] == "2021-01-01T03:00:00Z"  # bar stamped 02:00 closes at 03:00
    assert hourly["max_age_hours"] == 2.0  # the data module's 3 h from the stamp, from the close
    assert hourly["required"] is True
    assert len(rows) == len(pipeline.SOURCE_LABELS)


def test_load_raw_without_a_cache_says_what_to_do(tmp_path):
    with pytest.raises(PipelineError, match="no data yet: run `candle update`"):
        pipeline.load_raw(Settings(home=tmp_path))
