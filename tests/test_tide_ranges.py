"""Synthetic endpoint checks for the offline post-hoc range comparison."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts import tide_ranges as ranges


def _prices(n):
    times = pd.date_range("2023-01-01", periods=n, freq="h", tz="UTC")
    return pd.Series(100 + .1 * np.arange(n), index=times)


@pytest.mark.parametrize("h", [1, 4, 24])
def test_720_observed_overlapping_returns_through_the_origin(h):
    close = _prices(1000)
    result = ranges._trailing(close, h)
    first = h + 719
    assert result.iloc[:first].isna().all().all()
    assert result.iloc[first:].notna().all().all()
    for i in (first, first + 17, len(close) - 1):
        endpoints = np.arange(i - 719, i + 1)
        values = close.to_numpy()
        expected = np.quantile(values[endpoints] / values[endpoints - h], [.1, .9])
        np.testing.assert_allclose(result.iloc[i], expected, rtol=1e-13)
    # Change every outcome after this origin and compare with a physically truncated history.
    stop = first + 12
    close.iloc[stop + 1:] *= 50
    prior = ranges._trailing(close.iloc[:stop + 1], h)
    pd.testing.assert_frame_equal(result.iloc[:stop + 1], prior)
    pd.testing.assert_frame_equal(ranges._trailing(close, h).iloc[:stop + 1], prior)


@pytest.mark.parametrize("problem", ["absent", "invalid"])
def test_gap_never_bridged_even_when_endpoints_exist(problem):
    close = _prices(1700)
    gap, h = 800, 24
    if problem == "absent":
        close = close.drop(close.index[gap])
    else:
        close.iloc[gap] = 0
    result = ranges._trailing(close, h)
    assert result.iloc[gap - 1].notna().all()
    assert result.iloc[gap:gap + 720 + h].isna().all().all()
    assert result.iloc[gap + 720 + h].notna().all()


def test_score_both_tails_touches_and_only_matched_windows():
    close = _prices(724)
    close[:] = 100.
    close.iloc[-3:] = [101., 98., 102.]
    f = pd.DataFrame({
        "price": [100, 100, 101, 98], "actual": [100, 101, 98, 102],
        "lo_80": [1, 99, 99, 99], "hi_80": [10000, 101, 101, 101],
    }, index=close.index[719:-1])
    r = ranges._compare(f, close, 1)
    assert (r["original_n"], r["matched_n"], r["excluded"]) == (4, 3, 1)
    assert r["tide"] == {"coverage_80": 1 / 3, "width_80": 2, "winkler_80": (2 + 12 + 12) / 3}
    assert r["trailing_30d"] == {"coverage_80": 0, "width_80": 0, "winkler_80": 80 / 3}
    assert r["skill"] == pytest.approx(1 - 26 / 80)
    assert r["skill_ci95"] is None
    assert json.loads(json.dumps(r, allow_nan=False)) == r


def test_basket_quantiles_rebase_to_100_and_never_invent_a_skill():
    close = _prices(750)
    close[:] = 2.5
    f = pd.DataFrame({"price": 100, "actual": 100, "lo_80": 99, "hi_80": 101},
                     index=close.index[[696, 720]])
    r = ranges._compare(f, close, 1)
    assert r["matched_n"] == 1
    assert r["trailing_30d"] == {"coverage_80": 1., "width_80": 0., "winkler_80": 0.}
    assert r["skill"] is None and r["skill_ci95"] is None
    empty = ranges._compare(f.iloc[:1], close, 1)
    assert empty["matched_n"] == 0 and empty["tide"]["coverage_80"] is None
    assert empty["trailing_30d"]["winkler_80"] is None
    assert json.loads(json.dumps(empty, allow_nan=False)) == empty


def test_paired_percentile_interval_resamples_consecutive_30_day_blocks():
    times = pd.date_range("2023-01-01", periods=346, freq="D", tz="UTC")
    base = 1 + np.arange(len(times)) / 100
    tide = base * np.linspace(.6, 1.1, len(times))
    result = ranges._paired(times, tide, base)
    assert result["blocks"] == 12 and result["resamples"] == 2000
    assert result["skill"] == pytest.approx(1 - tide.sum() / base.sum())
    # Direct reconstruction from rows, including the partial last block.
    counts = np.random.default_rng(1729).multinomial(12, np.full(12, 1 / 12), size=2000)
    samples = []
    for draw in counts:
        idx = np.repeat(np.arange(len(times)), np.repeat(draw, 30)[:len(times)])
        samples.append(1 - tide[idx].sum() / base[idx].sum())
    assert result["skill_ci95"] == pytest.approx(np.quantile(samples, [.025, .975]))
    assert ranges._paired(times[:-16], tide[:-16], base[:-16])["skill_ci95"] is None
    assert ranges._paired(times, base, base)["skill_ci95"] is None


def test_reject_changed_predictions_before_comparison(tmp_path):
    directory = tmp_path / "artifacts/tide"
    directory.mkdir(parents=True)
    report = {
        "start": "2023-01-01T00:00:00Z", "end": "2023-12-01T00:00:00Z",
        "train_before": "2023-01-01T00:00:00Z", "model": "tide_v1",
        "symbols": ranges.audit.SYMBOLS, "predictions_sha256": "0" * 64,
    }
    (directory / "evaluation.json").write_text(json.dumps(report))
    pd.DataFrame({"lo_80": [10.], "hi_80": [20.]}).to_parquet(directory / "predictions.parquet")
    with pytest.raises(ValueError, match="predictions_sha256"):
        ranges.ranges(tmp_path)
