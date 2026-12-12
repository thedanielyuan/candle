"""Tests for rendering the HTML report (candle.report.render_report / write_report)."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from candle.report import ReportDataError, render_report, sample_report_data, write_report
from candle.report import fmt
from tests.helpers_report import external_references, parse_html

MAX_BYTES = 1_500_000
HOSTILE = '<script>alert("x")</script><img src=x onerror=alert(1)>'


@pytest.fixture(scope="module")
def sample() -> dict:
    return sample_report_data(seed=0)


@pytest.fixture(scope="module")
def html(sample) -> str:
    return render_report(sample)


def mutated(sample: dict, edit) -> dict:
    data = copy.deepcopy(sample)
    edit(data)
    return data


def q_at(data: dict, days: int, level: float) -> float:
    fc = data["forecast"]
    i = next(k for k, lv in enumerate(fc["levels"]) if abs(lv - level) < 1e-9)
    h = next(h for h in fc["horizons"] if h["days"] == days)
    return h["log_return_quantiles"][i]


def strip_second_benchmark(d: dict) -> None:
    """The input as it was before the second benchmark and the median test were added."""
    d["backtest"].pop("second_benchmark")
    for h in d["backtest"]["horizons"]:
        for k in ("second_benchmark_crps", "second_crps_skill", "second_crps_skill_p_value", "median_mae_p_value"):
            h["accuracy"].pop(k)
        for r in h["leaderboard"]:
            r.pop("second_crps_skill")
            r.pop("second_p_value")


def table_rows(html: str, css: str, index: int = 0) -> list[str]:
    """The text of each row (header row first) of the ``index``-th table with class ``css``."""
    table = re.findall(rf'<table class="{css}">.*?</table>', html, re.S)[index]
    return [parse_html("<!DOCTYPE html>" + row).text.strip() for row in re.findall(r"<tr.*?</tr>", table, re.S)]


def figure_html(html: str, fig_id: str) -> str:
    return re.search(rf'<figure class="chart" data-hover="{fig_id}".*?</figure>', html, re.S).group(0)


def lede_after(html: str, heading: str) -> str:
    """The text of the first lede paragraph after the heading that contains ``heading``."""
    start = html.index(heading)
    return parse_html("<!DOCTYPE html>" + re.search(r'<p class="lede">.*?</p>', html[start:], re.S).group(0)).text


# --------------------------------------------------------------------------------------
# the sample renders into a well-formed, self-contained, honest page
# --------------------------------------------------------------------------------------


def test_sample_is_well_formed(html):
    page = parse_html(html)
    for section in ("forecast", "trust", "drivers", "live", "data", "method"):
        assert section in page.ids
    assert page.tags.count("svg") >= 12
    assert page.tags.count("table") >= 8


def test_sample_contains_the_expected_numbers(sample, html):
    text = parse_html(html).text
    p0 = sample["forecast"]["origin_price"]
    assert fmt.usd(sample["spot"]["price"]) in text
    assert fmt.usd(p0) in text
    for days, when in ((1, "Sat 12 Dec, 00:00 UTC"), (7, "Fri 18 Dec, 00:00 UTC"), (30, "Sun 10 Jan, 00:00 UTC")):
        median = fmt.usd(p0 * math.exp(q_at(sample, days, 0.5)), sig=3)
        lo = fmt.usd(p0 * math.exp(q_at(sample, days, 0.1)), sig=3)
        hi = fmt.usd(p0 * math.exp(q_at(sample, days, 0.9)), sig=3)
        prob = fmt.prob(next(h["prob_up"] for h in sample["forecast"]["horizons"] if h["days"] == days))
        assert f"By {when}: most likely near {median}; 80% chance between {lo} and {hi}; {prob} chance" in text
    h1 = sample["backtest"]["horizons"][0]
    cov80 = next(c["observed"] for c in h1["coverage"] if c["nominal"] == 0.8)
    assert f"{fmt.pct(cov80)} of {fmt.count(h1['n'])} days (24 hours)" in text
    assert "This is a statistical forecast, not financial advice." in text
    assert "Generated Fri 11 Dec, 01:05 UTC by candle 0.1.0" in text


def test_sample_says_it_is_sample_data(sample, html):
    assert sample["notice"] in parse_html(html).text


def test_coin_flip_statement_when_direction_is_not_distinguishable(sample, html):
    one_day = sample["backtest"]["horizons"][0]["direction"]
    assert one_day["ci_low"] < 0.5 < one_day["ci_high"]  # the sample's 24-hour calls are a coin flip
    assert "cannot call up or down better than a coin flip at 24 hours" in parse_html(html).text

    def all_coin_flips(d):
        for h in d["backtest"]["horizons"]:
            h["direction"].update(ci_low=0.47, ci_high=0.53, p_value=0.6)

    text = parse_html(render_report(mutated(sample, all_coin_flips))).text
    assert ("The tool cannot call up or down better than a coin flip; what it can do is say how far the price "
            "is likely to move.") in text


# --------------------------------------------------------------------------------------
# model roles, plain descriptions and the base rate beside each chance of finishing higher
# --------------------------------------------------------------------------------------


def test_every_role_has_a_plain_label(sample, html):
    roles = {r["role"] for h in sample["backtest"]["horizons"] for r in h["leaderboard"]}
    assert roles == {"final", "ensemble", "member", "challenger", "benchmark"}
    page = parse_html(html)
    for label in ("final forecast", "intermediate ensemble", "ensemble member", "challenger, not in the ensemble",
                  "naive benchmark, not in the ensemble"):
        assert label in page.text, label
    assert 'class="is-final"' in html and 'class="is-benchmark"' in html
    panels = "".join(str(m) for m in re.findall(r'<figure class="chart" data-hover="mem-7".*?</figure>', html, re.S))
    assert "challenger," in panels and "not in the ensemble" in panels and "weight 30%" in panels


def test_models_are_described_in_plain_words_grouped_by_role(sample, html):
    text = parse_html(html).text
    assert "What these models are" in text
    groups = ["The final forecast", "Intermediate ensembles", "Ensemble members", "Challengers", "Naive benchmarks"]
    positions = [text.index(g) for g in groups]
    assert positions == sorted(positions)
    assert "A classical volatility model (GJR-GARCH) that reacts to recent large moves, falls more than rises." in text
    assert "gbm_vol plus a tree-based tilt of the centre; the same test, more flexible." in text
    assert "Skill is measured against two naive benchmarks: rw_ewma (no expected change" in text


def test_both_benchmarks_are_introduced(sample, html):
    text = parse_html(html).text
    assert ("Skill is measured against two naive benchmarks: rw_ewma (no expected change, with a range set by recent "
            "volatility) and rw_hist (every past price change over the same horizon, ignoring current "
            "conditions).") in text


def test_unknown_model_gets_a_neutral_description(sample):
    def rename(d):
        for h in d["backtest"]["horizons"]:
            for r in h["leaderboard"]:
                if r["model"] == "chronos":
                    r["model"] = "mystery_model"
        for b in d["drivers"]["members"]:
            for m in b["members"]:
                if m["model"] == "chronos":
                    m["model"] = "mystery_model"
        d["backtest"]["benchmark"] = "rw_custom"
        for h in d["backtest"]["horizons"]:
            for r in h["leaderboard"]:
                if r["model"] == "rw_ewma":
                    r["model"] = "rw_custom"

    text = parse_html(render_report(mutated(sample, rename))).text
    assert "mystery_model No description of this model is available." in text
    assert "Skill is measured against two naive benchmarks: rw_custom and rw_hist (every past" in text
    one = mutated(sample, rename)
    strip_second_benchmark(one)
    text = parse_html(render_report(one)).text
    assert "The benchmark, rw_custom, is a naive forecast that every model is measured against." in text


def test_running_text_says_the_final_forecast_not_its_raw_name(sample):
    text = parse_html(render_report(mutated(sample, lambda d: d["forecast"].update(model="zz_final_v9")))).text
    assert "the final forecast and every model behind it were refitted only on data available" in text
    assert "Backtest of the final forecast by horizon" in text
    assert "combined into the final forecast" in text
    assert "zz_final_v9 was" not in text and "into zz_final_v9" not in text


def card_sentences(html: str) -> list[str]:
    return [parse_html("<!DOCTYPE html>" + p).text.strip()
            for p in re.findall(r'<p class="sentence">.*?</p>', html, re.S)]


def test_cards_give_the_base_rate_beside_the_chance_of_finishing_higher(sample, html):
    s1, s7, s30 = card_sentences(html)
    up = {h["days"]: h["direction"]["always_up_hit_rate"] for h in sample["backtest"]["horizons"]}
    chance = {h["days"]: h["prob_up"] for h in sample["forecast"]["horizons"]}
    assert abs(chance[1] - up[1]) <= 0.05 < abs(chance[30] - up[30])  # the sample has both cases
    assert s1.endswith(f"For comparison, the price finished higher in {fmt.prob(up[1])} of all 24-hour periods in "
                       "the backtest, so this is about the usual odds, not a signal.")
    assert s30.endswith(f"For comparison, the price finished higher in {fmt.prob(up[30])} of all 30-day periods in "
                        "the backtest.")
    assert "Chance of finishing higher: Bitcoin has mostly drifted up" in parse_html(html).text


def test_base_rate_close_to_the_chance_is_called_the_usual_odds(sample):
    def close(d):
        h30 = next(h for h in d["backtest"]["horizons"] if h["days"] == 30)
        f30 = next(h for h in d["forecast"]["horizons"] if h["days"] == 30)
        h30["direction"]["always_up_hit_rate"] = f30["prob_up"] + 0.049

    s30 = card_sentences(render_report(mutated(sample, close)))[2]
    assert s30.endswith("so this is about the usual odds, not a signal.")


def test_no_base_rate_without_a_backtest_figure(sample):
    def drop(d):
        for h in d["backtest"]["horizons"]:
            h["direction"]["always_up_hit_rate"] = None

    out = render_report(mutated(sample, drop))
    assert all("For comparison" not in s for s in card_sentences(out))
    assert "Chance of finishing higher:" not in parse_html(out).text
    no_backtest = render_report(mutated(sample, lambda d: d.pop("backtest")))
    assert all("For comparison" not in s for s in card_sentences(no_backtest))


# --------------------------------------------------------------------------------------
# skill against both naive benchmarks, the median test, direction against always-up
# --------------------------------------------------------------------------------------


def _row(rows: list[str], label: str) -> str:
    return next(r for r in rows if r.startswith(label))


def test_scorecard_scores_against_each_benchmark(sample, html):
    rows = table_rows(html, "scorecard")
    ewma, hist = _row(rows, "Score against rw_ewma (CRPS skill)"), _row(rows, "Score against rw_hist (CRPS skill)")
    for h in sample["backtest"]["horizons"]:
        a = h["accuracy"]
        assert f"{fmt.signed_pct(a['crps_skill'])}{fmt.p_value(a['crps_skill_p_value'])}" in ewma
        assert f"{fmt.signed_pct(a['second_crps_skill'])}{fmt.p_value(a['second_crps_skill_p_value'])}" in hist
        assert f"{fmt.pct(a['median_mae'], 2)}{fmt.p_value(a['median_mae_p_value'])}" in _row(
            rows, "Typical miss of the median")
    assert "improvement in the overall probabilistic score over each naive benchmark" in parse_html(html).text


def test_scorecard_compares_direction_with_always_up_under_the_coin_flip_row(sample, html):
    rows = table_rows(html, "scorecard")
    i = next(k for k, r in enumerate(rows) if r.startswith("…compared with a coin flip (50%)"))
    assert rows[i + 1].startswith("…compared with always saying “up”")
    for h in sample["backtest"]["horizons"]:
        assert fmt.p_value(h["direction"]["p_value_vs_always_up"]) in rows[i + 1]

    def untested(d):
        for h in d["backtest"]["horizons"]:
            h["direction"]["p_value_vs_always_up"] = None

    assert not any(r.startswith("…compared with always saying") for r in
                   table_rows(render_report(mutated(sample, untested)), "scorecard"))


def test_leaderboards_have_a_skill_column_per_benchmark(sample, html):
    for k, h in enumerate(sample["backtest"]["horizons"]):
        rows = table_rows(html, "leaderboard", k)
        assert rows[0] == "ModelRoleScored daysCRPSSkill vs rw_ewmaSkill vs rw_hist80% range heldDirection right"
        assert _row(rows, "rw_ewma").count("the reference") == 1
        assert _row(rows, "rw_hist").count("the reference") == 1
        final = next(r for r in h["leaderboard"] if r["model"] == "final")
        p = final["second_p_value"]
        verdict = "no" if p >= 0.05 else ("yes, better" if final["second_crps_skill"] > 0 else "yes, worse")
        assert f"{fmt.signed_pct(final['second_crps_skill'])}{verdict} · {fmt.p_value(p)}" in _row(rows, "final")
    lede = lede_after(html, "Every model, scored")
    assert "Skill is the improvement over each naive benchmark (rw_ewma and rw_hist)" in lede


def test_skill_verdicts_appear_per_horizon_and_in_the_summary(sample, html):
    text = parse_html(html).text
    for h in sample["backtest"]["horizons"]:
        assert f"Overall score (CRPS skill) at {'24 hours' if h['days'] == 1 else str(h['days']) + ' days'}:" in text
    assert "Against both naive benchmarks (rw_ewma and rw_hist), its overall score (CRPS) shows" in text


def test_median_is_called_more_accurate_only_where_its_test_says_so(sample, html):
    text = parse_html(html).text
    by_days = {h["days"]: h["accuracy"] for h in sample["backtest"]["horizons"]}
    assert by_days[1]["median_mae_p_value"] >= 0.05 > by_days[7]["median_mae_p_value"]  # the sample has both
    assert f"less than assuming no change ({fmt.p_value(by_days[7]['median_mae_p_value'])})" in text
    assert "no more accurate than assuming the price stays where it is: typical miss " \
           f"{fmt.pct(by_days[1]['median_mae'], 2)} against {fmt.pct(by_days[1]['no_change_mae'], 2)} (24 hours, " \
           f"{fmt.p_value(by_days[1]['median_mae_p_value'])})" in text


def test_input_without_the_second_benchmark_renders_as_before(sample):
    out = render_report(mutated(sample, strip_second_benchmark))
    text = parse_html(out).text
    assert "rw_hist" in text  # still on the leaderboard as a benchmark
    rows = table_rows(out, "scorecard")
    assert [r for r in rows if r.startswith("Score against")] == [_row(rows, "Score against rw_ewma (CRPS skill)")]
    assert table_rows(out, "leaderboard")[0] == ("ModelRoleScored daysCRPSSkill vs rw_ewma80% range heldDirection "
                                                 "rightDifferent from rw_ewma?")
    assert "The benchmark, rw_ewma, is a naive forecast: no expected change, with a range set by recent volatility." in text
    assert "Against the rw_ewma benchmark, its overall score (CRPS) shows" in text
    assert "less than assuming no change" not in text  # no median test: no claim


# --------------------------------------------------------------------------------------
# prices at the forecast's hour are labelled by that hour
# --------------------------------------------------------------------------------------


def _shift(t: str, hours: int) -> str:
    return (datetime.fromisoformat(t) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def at_three_utc(d: dict) -> None:
    """The forecast as the live tool issues it at 03:00: history at 03:00 on earlier days."""
    for r in d["history"]:
        r["time"] = _shift(r["time"], 3)
    d["forecast"]["origin"] = _shift(d["forecast"]["origin"], 3)
    d["generated_at"] = _shift(d["generated_at"], 3)
    d["spot"]["time"] = _shift(d["spot"]["time"], 3)


def test_the_lead_sentence_names_the_starting_price_not_a_daily_close(sample, html):
    text = parse_html(html).text
    assert f"The forecast starts from the price of {fmt.usd(sample['forecast']['origin_price'])} at Fri 11 Dec, " \
           "00:00 UTC." in text
    assert "starts from the daily close" not in text


def test_history_at_another_hour_is_labelled_with_that_hour(sample):
    out = render_report(mutated(sample, at_three_utc))
    fan = figure_html(out, "fan")
    text = parse_html("<!DOCTYPE html>" + fan).text
    assert "daily close" not in text.lower() and "daily close" not in fan.lower()
    assert "Price at 03:00 UTC each day" in text  # legend
    assert "The last 180 days of prices at 03:00 UTC each day and the forecast" in text  # caption
    assert "Price at 03:00 UTC each day, last 180 days" in text  # table caption
    assert re.search(r'aria-label="Fan chart of the Bitcoin price in US dollars\. Prices at 03:00 UTC each day from ', fan)
    hover = json.loads(next(js for attrs, js in parse_html(out).scripts if attrs.get("id") == "hover-fan"))
    assert "price at 03:00 UTC" in json.dumps(hover) and "daily close" not in json.dumps(hover)
    page = parse_html(out).text
    assert "The forecast starts from the price of" in page and "Fri 11 Dec, 03:00 UTC." in page


def test_history_at_midnight_is_called_the_daily_close(html):
    text = parse_html("<!DOCTYPE html>" + figure_html(html, "fan")).text
    assert "Daily close, 00:00 UTC" in text
    assert "The last 180 days of daily closes at 00:00 UTC and the forecast" in text


def test_the_recent_one_day_forecasts_say_their_closes_are_at_midnight(sample):
    for data in (sample, mutated(sample, at_three_utc)):
        out = render_report(data)
        lede = lede_after(out, "one-day forecasts</h3>")
        assert lede.startswith("These are the backtest's forecasts of daily closes at 00:00 UTC. Of the last 120")
        caption = parse_html("<!DOCTYPE html>" + figure_html(out, "recent")).text
        assert "forecast for the next day's close at 00:00 UTC" in caption


# --------------------------------------------------------------------------------------
# rolling calibration and the live record
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("window,count", [(365, "12"), (180, "six")])
def test_rolling_caption_warns_how_few_long_periods_a_window_holds(sample, window, count):
    out = render_report(mutated(sample, lambda d: d["backtest"].update(rolling_window_days=window)))
    caption = parse_html("<!DOCTYPE html>" + figure_html(out, "rolling")).text
    assert (f"A {window}-day window holds only about {count} separate 30-day periods, so the 30-day line swings "
            "widely by chance.") in caption


def test_no_external_requests(html):
    assert external_references(html) == []


def test_external_reference_check_catches_offenders(html):
    for bad in ('<img src="https://example.com/x.png">', '<link rel="stylesheet" href="//cdn.example/x.css">',
                '<div style="background: url(data.png)"></div>', '<script src="x.js"></script>',
                "<script>fetch('/x')</script>"):
        assert external_references(html.replace("</main>", bad + "</main>")), bad


def test_size_limit(html):
    assert len(html.encode("utf-8")) < MAX_BYTES


def test_daily_rolling_coverage_stays_well_under_the_size_limit(sample):
    """Ten years of daily rolling points per horizon are thinned for drawing, not all embedded."""

    def daily(d):
        end = datetime(2026, 12, 10, tzinfo=timezone.utc)
        for h in d["backtest"]["horizons"]:
            h["rolling_coverage"] = [
                {"time": (end - timedelta(days=k)).strftime("%Y-%m-%dT%H:%M:%SZ"), "observed": 0.75 + 0.05 * math.sin(k / 40)}
                for k in reversed(range(3650))
            ]

    out = render_report(mutated(sample, daily))
    assert len(out.encode("utf-8")) < 0.6 * MAX_BYTES
    page = parse_html(out)
    rolling = next(json.loads(js) for attrs, js in page.scripts if attrs.get("id") == "hover-rolling")
    assert 300 <= len(rolling["points"]) <= 600
    assert rolling["points"][-1]["title"].startswith("window ending 10 Dec 2026")  # the newest point is kept


def test_no_buy_sell_language(html):
    text = parse_html(html).text.lower()
    for word in (" buy", " sell", "bullish", "bearish", "take profit", "stop loss", "go long", "go short"):
        assert word not in text, word


def test_no_raw_missing_values(html):
    text = parse_html(html).text
    for bad in ("nan", "NaN", "None", "inf", "e+0", "e-0"):
        assert f" {bad} " not in f" {text} " and f"{bad}%" not in text, bad


def test_charts_have_text_alternatives_and_tables(html):
    page = parse_html(html)
    assert html.count('role="img"') >= page.tags.count("svg") - 0
    assert html.count('aria-label="') >= page.tags.count("svg")
    assert html.count('class="tableview"') >= 5


def test_hover_payloads_are_valid_json(html):
    page = parse_html(html)
    payloads = [json.loads(js) for attrs, js in page.scripts if attrs.get("type") == "application/json"]
    assert len(payloads) >= 9
    for p in payloads:
        assert p["axis"] in ("x", "y")
        fs = [pt["f"] for pt in p["points"]]
        assert fs == sorted(fs)


# --------------------------------------------------------------------------------------
# determinism
# --------------------------------------------------------------------------------------


def test_same_input_gives_identical_output(sample, html):
    assert render_report(copy.deepcopy(sample)) == html
    assert render_report(json.loads(json.dumps(sample))) == html


def test_output_does_not_depend_on_hash_seed_or_timezone(tmp_path):
    code = (
        "import sys; from candle.report import render_report, sample_report_data; "
        "sys.stdout.write(render_report(sample_report_data(seed=1)))"
    )
    outputs = []
    for seed, tz in (("1", "UTC"), ("2", "America/New_York")):
        env = {**os.environ, "PYTHONHASHSEED": seed, "TZ": tz, "LC_ALL": "C"}
        run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        outputs.append(run.stdout)
    assert outputs[0] == outputs[1]
    assert outputs[0] == render_report(sample_report_data(seed=1))


# --------------------------------------------------------------------------------------
# edge cases
# --------------------------------------------------------------------------------------


def test_invalid_input_raises_naming_the_field(sample):
    with pytest.raises(ReportDataError) as info:
        render_report(mutated(sample, lambda d: d["forecast"]["horizons"][0].update(prob_up=2.0)))
    assert info.value.field == "forecast.horizons[0].prob_up"


def test_empty_live_record(sample):
    out = render_report(mutated(sample, lambda d: d.update(live=[])))
    assert "This tool has no live record yet" in parse_html(out).text


def test_live_record_without_matured_forecasts(sample):
    def pending_only(d):
        d["live"] = [r for r in d["live"] if r["realized"] is None]

    pending = sum(1 for r in sample["live"] if r["realized"] is None)
    lede = lede_after(render_report(mutated(sample, pending_only)), 'id="h-live"')
    assert lede == f"No forecast issued by this tool has matured yet; {pending} are pending."


def test_live_record_with_matured_and_pending_forecasts(sample, html):
    pending = sum(1 for r in sample["live"] if r["realized"] is None)
    assert lede_after(html, 'id="h-live"').endswith(f" {pending} more are still pending.")


def test_years_of_live_record_and_recent_forecasts_stay_small(sample):
    """The live table lists only the newest rows and the strip only the newest 120 days."""
    end = datetime(2026, 12, 10, tzinfo=timezone.utc)

    def grow(d):
        issued = []
        for k in range(1095):  # three years, three horizons a day
            origin = end - timedelta(days=k + 31)
            for days in (1, 7, 30):
                issued.append({"issued_at": (origin + timedelta(minutes=12)).isoformat(), "origin": origin.isoformat(),
                               "days": days, "origin_price": 90_000.0, "median": 90_100.0, "lo_80": 85_000.0,
                               "hi_80": 95_000.0, "prob_up": 0.51, "realized": 91_000.0 if k % 5 else 99_000.0})
        d["live"] = issued
        d["backtest"]["recent"] = [
            {"target_time": (end - timedelta(days=k)).isoformat(), "lo_80": 85_000.0, "median": 90_000.0,
             "hi_80": 95_000.0, "realized": 90_500.0}
            for k in reversed(range(1000))
        ]

    out = render_report(mutated(sample, grow))
    assert len(out.encode("utf-8")) < 0.6 * MAX_BYTES
    text = parse_html(out).text
    assert "The newest 90 of 3,285 forecasts issued by this tool" in text
    assert "2,628 of 3,285 matured forecasts landed inside their 80% range (80%)." in text
    assert "Of the last 120 one-day forecasts, 120 (100%) closed inside the 80% range" in text


def test_a_horizon_with_no_forecast(sample):
    def drop_30(d):
        h = d["forecast"]["horizons"][2]
        h["log_return_quantiles"] = None
        h["prob_up"] = None
        h["note"] = "Not enough history for the 30-day models."

    out = render_report(mutated(sample, drop_30))
    text = parse_html(out).text
    assert "Next 30 days" in text and "no forecast" in text
    assert "Not enough history for the 30-day models." in text
    assert "next 7 days" in text  # the cone now ends at the last available horizon
    assert "interpolated smoothly between the 1 and 7-day forecasts" in text
    assert "30-day forecasts the bands" not in text


def test_no_forecast_at_all(sample):
    def drop_all(d):
        for h in d["forecast"]["horizons"]:
            h["log_return_quantiles"] = None
            h["prob_up"] = None

    out = render_report(mutated(sample, drop_all))
    assert "The model produced no forecast for any horizon." in parse_html(out).text
    assert external_references(out) == []


def test_missing_probability_is_explained(sample):
    out = render_report(mutated(sample, lambda d: d["forecast"]["horizons"][0].update(prob_up=None)))
    assert "the chance of finishing higher was not reported" in parse_html(out).text


def test_nan_metrics_render_as_dashes_with_reasons(sample):
    def blank(d):
        for h in d["backtest"]["horizons"]:
            for k in h["accuracy"]:
                h["accuracy"][k] = math.nan
            for k in h["direction"]:
                h["direction"][k] = math.nan
            for c in h["coverage"]:
                c["observed"] = math.nan
            for r in h["leaderboard"]:
                r["crps"] = r["hit_rate"] = r["p_value"] = math.nan
        d["drivers"]["volatility"]["percentile"] = math.nan

    out = render_report(mutated(sample, blank))
    text = parse_html(out).text
    assert "— not measured" in text and "— no direction call" in text and "— not reported" in text
    assert "nan" not in text.lower().replace("financial", "").replace("nance", "")
    assert "How that compares with history was not reported." in text


def test_stale_and_missing_required_sources_raise_a_warning(sample):
    def stale(d):
        d["sources"][0]["last_time"] = "2026-12-09T00:00:00Z"
        d["sources"][1]["last_time"] = None

    page = parse_html(render_report(mutated(sample, stale)))
    assert "Required data is stale: Binance BTC/USDT hourly candles" in page.text
    assert "Required data is missing: Bitstamp BTC/USD daily history" in page.text
    assert "2 d 1 h" in page.text


def test_fresh_sources_raise_no_warning(html):
    assert 'role="alert"' not in html


def test_old_forecast_is_flagged(sample):
    out = render_report(mutated(sample, lambda d: d.update(generated_at="2026-12-14T09:00:00Z")))
    assert "This forecast is old" in parse_html(out).text


@pytest.mark.parametrize("scale", [1e-7, 150.0])
def test_very_small_and_very_large_prices(sample, scale):
    def rescale(d):
        d["spot"]["price"] *= scale
        d["forecast"]["origin_price"] *= scale
        for r in d["history"]:
            r["close"] *= scale
        for r in d["backtest"]["recent"]:
            for k in ("lo_80", "median", "hi_80", "realized"):
                r[k] *= scale
        for r in d["live"]:
            for k in ("origin_price", "median", "lo_80", "hi_80", "realized"):
                if r[k] is not None:
                    r[k] *= scale

    data = mutated(sample, rescale)
    out = render_report(data)
    page = parse_html(out)
    assert fmt.usd(data["spot"]["price"]) in page.text
    assert "e-" not in fmt.usd(data["spot"]["price"]) and "e+" not in fmt.usd(data["spot"]["price"])
    for label in re.findall(r'class="tick"[^>]*>([^<]*)<', out):
        assert "e+" not in label and "e-" not in label and label.strip(), label
    assert external_references(out) == []


def test_single_model_on_the_leaderboard(sample):
    def one(d):
        for h in d["backtest"]["horizons"]:
            h["leaderboard"] = [r for r in h["leaderboard"] if r["role"] == "final"]

    text = parse_html(render_report(mutated(sample, one))).text
    assert "Only one model was scored" in text


def test_optional_sections_missing(sample):
    def strip(d):
        for key in ("backtest", "drivers", "live", "sources", "notice"):
            d.pop(key)

    out = render_report(mutated(sample, strip))
    text = parse_html(out).text
    assert "No backtest results were supplied" in text
    assert "No details about the models and inputs" in text
    assert "This tool has no live record yet" in text
    assert "cannot confirm that its inputs are up to date" in text
    assert external_references(out) == []


def test_empty_history(sample):
    out = render_report(mutated(sample, lambda d: d.update(history=[])))
    assert "No price history was supplied." in out


def test_strings_with_html_or_script_are_escaped(sample):
    def poison(d):
        d["notice"] = HOSTILE
        d["spot"]["source"] = HOSTILE
        d["forecast"]["model"] = HOSTILE
        d["backtest"]["benchmark"] = HOSTILE
        d["backtest"]["horizons"][0]["leaderboard"][0]["model"] = HOSTILE
        d["drivers"]["members"][0]["members"][0]["model"] = HOSTILE
        d["drivers"]["indicators"][0]["name"] = HOSTILE
        d["drivers"]["indicators"][0]["meaning"] = HOSTILE
        d["sources"][0]["name"] = HOSTILE
        d["sources"][0]["note"] = HOSTILE
        d["forecast"]["horizons"][2]["log_return_quantiles"] = None
        d["forecast"]["horizons"][2]["note"] = HOSTILE

    out = render_report(mutated(sample, poison))
    assert "<script>alert" not in out and "<img" not in out
    assert "&lt;script&gt;alert" in out
    page = parse_html(out)
    executable = [js for attrs, js in page.scripts if attrs.get("type") != "application/json"]
    assert len(executable) == 1 and "alert" not in executable[0]
    for attrs, js in page.scripts:
        if attrs.get("type") == "application/json":
            json.loads(js)
    assert HOSTILE in page.text  # shown to the reader as text, intact
    assert external_references(out) == []


# --------------------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------------------


def test_write_report_creates_folders(sample, tmp_path):
    path = write_report(sample, tmp_path / "nested" / "out.html")
    assert isinstance(path, Path) and path.exists()
    assert path.read_text(encoding="utf-8") == render_report(sample)
