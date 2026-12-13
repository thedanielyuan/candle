"""Render the primary hourly forecast and its independent comparisons offline."""

import re

import numpy as np
import pandas as pd
import pytest

from candle.lab.live import MODEL, warning_record
from candle.lab.metrics import score
from candle.report import render_site
from tests.helpers_report import parse_html
from tests.test_dashboard_render import dashboard


@pytest.fixture
def ensemble(dashboard, monkeypatch):
    report, live, _ = dashboard
    # Two identical weeks with 75% hits in the middle band and no strong calls.
    y = pd.DataFrame({"move": .01, "up": 1., "pump": 0., "dump": 0.},
                     index=pd.date_range("2025-01-06", periods=336, freq="h", tz="UTC"))
    pred = np.tile([.57, .01, -.02, .02, .1, .1], (len(y), 1))
    pred[::4, 0] = .43
    scores = score(y, pred)
    record = {"nonflat": len(y), "models": {"ensemble": scores}}
    monkeypatch.setattr("candle.report.render.record", lambda: {h: record for h in ("1", "4", "24")})

    old = live["intraday"]
    intraday = {**old, "horizons": [dict(r, warning_cutoff=.2, warn_pump=False,
                warn_dump=False, prob_pump=.01, prob_dump=.02) for r in old["horizons"]]}
    direction = {**old, "model": "hourly_direction_v2", "regime": "Quiet",
                 "horizons": [dict(r, prob_up=.81, signal="Up", backtest=None) for r in old["horizons"]]}
    rows = []
    for row, p, label, pump, dump in zip(old["horizons"], [.61, .43, .53],
            ["Likely higher", "Likely lower", "No edge right now"],
            [.2, .19999, .11], [.09, .32, .16], strict=True):
        rows.append(dict(row, prob_up=p, verdict=label, high_conviction=p >= .6,
                         expected_price=old["origin_price"] * .99, expected_move=-.01,
                         warning_cutoff=.2, prob_pump=pump, prob_dump=dump,
                         warn_pump=pump >= .2, warn_dump=dump >= .2,
                         backtest=dict(n=345, n_direction=336, hit_rate=.75,
                                       warnings=warning_record(scores))))
    outlook = {**old, "model": MODEL, "horizons": rows}
    return report, dict(live, outlook=outlook, intraday=intraday, direction=direction)


def test_ensemble_owns_the_primary_odds_and_warnings(ensemble):
    report, live = ensemble
    html = render_site(report, live=live)
    text = parse_html(html).text
    main = text.split("Price history & daily forecasts")[0]
    for label in ("Likely higher", "Likely lower", "No edge right now"):
        assert label in main
    assert main.count("High conviction") == 1
    assert "43.0% higher" in main and "57.0% at or below" in main
    assert "Expected close $91,476 −1.00%" in main
    assert "75.0% direction accuracy · 336 historical tests" in main
    assert "81.0%" not in main and "Above 81.0%" in text
    assert "Pump warning · 20% trigger" in main and "Dump warning · 20% trigger" in main
    assert "No alert · 20% trigger" in main and "<20%" in main and "32.0%" in main


def test_expiry_and_warning_selection_share_a_deadline(ensemble):
    report, live = ensemble
    one, four, _ = live["outlook"]["horizons"]
    html = render_site(dict(report, generated_at=one["target_time"]), live=live)
    for row, expired, selected in [(one, "true", "false"), (four, "false", "true")]:
        h, end = row["hours"], row["target_time"]
        button = html.split(f'data-call="{h}"', 1)[1].split(">", 1)[0]
        assert f'aria-pressed="{selected}"' in button and f'data-expired="{expired}"' in button
        panels = re.findall(fr'<[^>]*data-pair="{h}"[^>]*>', html)
        assert len(panels) >= 3
        assert all(f'data-until="{end}"' in panel and f'data-expired="{expired}"' in panel
                   and (" hidden" in panel) == (expired == "true") for panel in panels)
    assert "Window ended" in parse_html(html).text


def test_track_record_distinguishes_confidence_bands_and_legacy_results(ensemble):
    report, live = ensemble
    text = parse_html(render_site(report, live=live)).text
    assert "Pump and dump warnings at 20% risk" in text
    for label in ("Historical hourly forecasts", "Pump and dump warnings", "Sharp move accuracy"):
        assert label + " · previous model" in text
    for band in ("50% to <55%", "55% to <60%", "60–100%"):
        assert text.count(band) == 3
    assert "252 / 336" in text and "(75.0% to 75.0%)" in text and "0 moves" in text


def test_missing_models_do_not_mislabel_the_forecast(ensemble):
    report, live = ensemble
    solo = dict(live, direction=None, intraday=None, shadow={"horizons": []})
    text = parse_html(render_site(report, live=solo)).text
    assert "Expected close" in text and "Hourly outlook unavailable" not in text
    fallback = parse_html(render_site(report, live=dict(live, outlook=None))).text
    assert "comparison estimates only" in fallback and "Reference close" in fallback
    assert "Expected close" not in fallback and "Direction by confidence" not in fallback
    empty = parse_html(render_site(report, live={"market": live["market"]})).text
    assert "Hourly forecast unavailable" in empty and "No edge right now" not in empty
