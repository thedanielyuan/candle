"""Tests for the report input schema and its validation (candle.report.schema)."""

from __future__ import annotations

import copy
import json
import math

import pytest

from candle.report import ReportDataError, sample_report_data, validate_report_data
from candle.report.schema import REQUIRED_LEVELS, ROLES, SCHEMA_VERSION


@pytest.fixture(scope="module")
def sample() -> dict:
    return sample_report_data(seed=0)


def mutated(sample: dict, edit) -> dict:
    data = copy.deepcopy(sample)
    edit(data)
    return data


def expect_error(data: dict, field: str, *fragments: str) -> ReportDataError:
    with pytest.raises(ReportDataError) as info:
        validate_report_data(data)
    err = info.value
    assert err.field == field, f"error names {err.field!r}, expected {field!r}: {err}"
    assert str(err).startswith(field + ":"), str(err)
    for fragment in fragments:
        assert fragment in str(err), f"{fragment!r} not in {str(err)!r}"
    return err


# --------------------------------------------------------------------------------------
# the sample is valid, JSON-serialisable and deterministic
# --------------------------------------------------------------------------------------


def test_sample_is_valid_and_json_round_trips(sample):
    validate_report_data(sample)
    text = json.dumps(sample, allow_nan=False)
    validate_report_data(json.loads(text))
    assert sample["schema_version"] == SCHEMA_VERSION


def test_sample_is_deterministic_per_seed():
    a = json.dumps(sample_report_data(seed=3), sort_keys=True)
    b = json.dumps(sample_report_data(seed=3), sort_keys=True)
    c = json.dumps(sample_report_data(seed=4), sort_keys=True)
    assert a == b and a != c


def test_sample_covers_every_section(sample):
    assert [h["days"] for h in sample["forecast"]["horizons"]] == [1, 7, 30]
    assert len(sample["history"]) >= 180
    bt = sample["backtest"]
    assert [h["days"] for h in bt["horizons"]] == [1, 7, 30]
    assert len(bt["recent"]) == 120
    assert all(len(h["leaderboard"]) >= 4 for h in bt["horizons"])
    assert sample["drivers"]["indicators"] and sample["drivers"]["members"]
    assert any(row["realized"] is None for row in sample["live"])
    assert any(row["realized"] is not None for row in sample["live"])
    assert any(src["required"] for src in sample["sources"])
    assert sample["notice"], "sample data must say it is not a real forecast"


# --------------------------------------------------------------------------------------
# errors name the offending field
# --------------------------------------------------------------------------------------


def test_top_level_must_be_a_mapping():
    with pytest.raises(ReportDataError) as info:
        validate_report_data([1, 2])  # type: ignore[arg-type]
    assert info.value.field == "(root)"


def test_missing_required_key(sample):
    expect_error(mutated(sample, lambda d: d.pop("spot")), "spot", "required")
    expect_error(mutated(sample, lambda d: d["forecast"].pop("origin_price")), "forecast.origin_price", "required")


def test_unknown_key_is_rejected_with_the_allowed_keys(sample):
    err = expect_error(mutated(sample, lambda d: d["spot"].update(prise=1.0)), "spot.prise", "unknown key")
    assert "price" in str(err)


def test_schema_version(sample):
    expect_error(mutated(sample, lambda d: d.update(schema_version=99)), "schema_version", str(SCHEMA_VERSION))


@pytest.mark.parametrize(
    "edit,field,fragment",
    [
        (lambda d: d["spot"].update(price=-5.0), "spot.price", "> 0"),
        (lambda d: d["spot"].update(price=float("nan")), "spot.price", "finite"),
        (lambda d: d["spot"].update(price="97000"), "spot.price", "number"),
        (lambda d: d["spot"].update(price=True), "spot.price", "number"),
        (lambda d: d["spot"].update(price=float("inf")), "spot.price", "finite"),
        (lambda d: d["spot"].update(source=""), "spot.source", "non-empty"),
        (lambda d: d["forecast"]["horizons"][1].update(prob_up=1.3), "forecast.horizons[1].prob_up", "[0, 1]"),
        (lambda d: d["forecast"]["horizons"][2].update(days=0), "forecast.horizons[2].days", ">= 1"),
        (lambda d: d["forecast"]["horizons"][2].update(days=1), "forecast.horizons[2].days", "duplicate"),
        (lambda d: d["forecast"]["horizons"][0].update(days=1.5), "forecast.horizons[0].days", "integer"),
        (lambda d: d["history"][3].update(close=0.0), "history[3].close", "> 0"),
        (lambda d: d["backtest"]["horizons"][0]["direction"].update(hit_rate=2.0),
         "backtest.horizons[0].direction.hit_rate", "[0, 1]"),
        (lambda d: d["backtest"]["horizons"][1]["leaderboard"][0].update(role="winner"),
         "backtest.horizons[1].leaderboard[0].role", "final, ensemble, member, challenger, benchmark"),
        (lambda d: d["drivers"]["members"][0]["members"][0].pop("role"),
         "drivers.members[0].members[0].role", "missing"),
        (lambda d: d["drivers"]["members"][0]["members"][0].update(role="hero"),
         "drivers.members[0].members[0].role", "challenger"),
        (lambda d: d["drivers"]["members"][0]["members"][2].update(role="final"),
         "drivers.members[0].members[2].role", "drawn from forecast"),
        (lambda d: d["drivers"]["members"][0]["members"][0].update(weight=0.1),
         "drivers.members[0].members[0].weight", "only an ensemble member has a weight"),
        (lambda d: d["drivers"]["indicators"][0].update(kind="emoji"), "drivers.indicators[0].kind", "percent"),
        (lambda d: d["sources"][0].update(max_age_hours=0), "sources[0].max_age_hours", "> 0"),
        (lambda d: d["sources"][0].update(required="yes"), "sources[0].required", "boolean"),
        (lambda d: d["live"][0].update(days=-7), "live[0].days", ">= 1"),
    ],
)
def test_bad_values_name_their_field(sample, edit, field, fragment):
    expect_error(mutated(sample, edit), field, fragment)


@pytest.mark.parametrize(
    "value,fragment",
    [
        ("2026-12-11 00:00:00", "UTC offset"),
        ("2026-12-11T00:00:00+02:00", "UTC"),
        ("yesterday", "ISO-8601"),
        (1796947200, "string"),
    ],
)
def test_timestamps_must_be_iso_utc(sample, value, fragment):
    expect_error(mutated(sample, lambda d: d.update(generated_at=value)), "generated_at", fragment)


def test_timestamp_with_z_and_with_offset_are_both_accepted(sample):
    validate_report_data(mutated(sample, lambda d: d.update(generated_at="2026-12-11T01:05:00+00:00")))
    validate_report_data(mutated(sample, lambda d: d.update(generated_at="2026-12-11T01:05:00Z")))


def test_quantile_levels_must_include_the_reported_bands(sample):
    def drop_level(d):
        i = d["forecast"]["levels"].index(0.1)
        d["forecast"]["levels"].pop(i)
        for h in d["forecast"]["horizons"]:
            h["log_return_quantiles"].pop(i)

    err = expect_error(mutated(sample, drop_level), "forecast.levels", "0.1")
    assert all(f"{lv:g}" in str(err) for lv in REQUIRED_LEVELS)


def test_quantiles_must_match_levels_and_be_sorted(sample):
    expect_error(
        mutated(sample, lambda d: d["forecast"]["horizons"][0]["log_return_quantiles"].pop()),
        "forecast.horizons[0].log_return_quantiles", "length",
    )

    def unsort(d):
        q = d["forecast"]["horizons"][1]["log_return_quantiles"]
        q[2], q[3] = q[3] + 0.01, q[2]

    expect_error(mutated(sample, unsort), "forecast.horizons[1].log_return_quantiles", "non-decreasing")

    def nan_inside(d):
        d["forecast"]["horizons"][1]["log_return_quantiles"][4] = math.nan

    expect_error(mutated(sample, nan_inside), "forecast.horizons[1].log_return_quantiles[4]", "finite")


def test_history_must_be_increasing_and_not_after_the_origin(sample):
    def swap(d):
        d["history"][5]["time"], d["history"][6]["time"] = d["history"][6]["time"], d["history"][5]["time"]

    expect_error(mutated(sample, swap), "history[6].time", "increasing")
    late = mutated(sample, lambda d: d["history"].append({"time": "2030-01-01T00:00:00Z", "close": 1.0}))
    expect_error(late, f"history[{len(sample['history'])}].time", "after the forecast origin")


def test_nullable_numbers_accept_none_and_nan(sample):
    def blank(d):
        d["backtest"]["horizons"][0]["accuracy"]["crps_skill"] = None
        d["backtest"]["horizons"][0]["direction"]["ci_low"] = math.nan
        d["forecast"]["horizons"][2]["log_return_quantiles"] = None
        d["forecast"]["horizons"][2]["prob_up"] = None

    validate_report_data(mutated(sample, blank))


def test_optional_sections_may_be_omitted(sample):
    def strip(d):
        for key in ("backtest", "drivers", "live", "sources", "notice"):
            d.pop(key)

    validate_report_data(mutated(sample, strip))


def test_at_most_one_final_model_per_leaderboard(sample):
    def two_finals(d):
        for row in d["backtest"]["horizons"][0]["leaderboard"][:2]:
            row["role"] = "final"

    expect_error(mutated(sample, two_finals), "backtest.horizons[0].leaderboard[1].role", "one")


# --------------------------------------------------------------------------------------
# the second benchmark and the median test are optional
# --------------------------------------------------------------------------------------

SECOND_ACCURACY = ("second_benchmark_crps", "second_crps_skill", "second_crps_skill_p_value")


def strip_second_benchmark_and_median_test(d: dict) -> None:
    d["backtest"].pop("second_benchmark")
    for h in d["backtest"]["horizons"]:
        for k in (*SECOND_ACCURACY, "median_mae_p_value"):
            h["accuracy"].pop(k)
        for r in h["leaderboard"]:
            r.pop("second_crps_skill")
            r.pop("second_p_value")


def test_sample_has_a_second_benchmark_and_a_median_test(sample):
    bt = sample["backtest"]
    assert (bt["benchmark"], bt["second_benchmark"]) == ("rw_ewma", "rw_hist")
    for h in bt["horizons"]:
        a = h["accuracy"]
        assert all(a[k] is not None for k in (*SECOND_ACCURACY, "median_mae_p_value"))
        rows = {r["model"]: r for r in h["leaderboard"]}
        assert rows["rw_hist"]["second_crps_skill"] == 0.0 and rows["rw_hist"]["second_p_value"] is None
        assert rows["final"]["second_crps_skill"] == pytest.approx(a["second_crps_skill"])
        assert rows["final"]["second_p_value"] == pytest.approx(a["second_crps_skill_p_value"])


def test_data_without_the_new_optional_fields_is_valid(sample):
    validate_report_data(mutated(sample, strip_second_benchmark_and_median_test))


@pytest.mark.parametrize(
    "edit,field,fragment",
    [
        (lambda d: d["backtest"]["horizons"][0]["accuracy"].update(second_crps_skill_p_value=1.5),
         "backtest.horizons[0].accuracy.second_crps_skill_p_value", "[0, 1]"),
        (lambda d: d["backtest"]["horizons"][1]["accuracy"].update(second_benchmark_crps=-0.1),
         "backtest.horizons[1].accuracy.second_benchmark_crps", ">= 0"),
        (lambda d: d["backtest"]["horizons"][2]["accuracy"].update(median_mae_p_value=-0.2),
         "backtest.horizons[2].accuracy.median_mae_p_value", "[0, 1]"),
        (lambda d: d["backtest"]["horizons"][0]["leaderboard"][3].update(second_p_value="0.2"),
         "backtest.horizons[0].leaderboard[3].second_p_value", "number"),
        (lambda d: d["backtest"].update(second_benchmark="rw_ewma"), "backtest.second_benchmark", "differ"),
        (lambda d: d["backtest"].update(second_benchmark=None), "backtest.horizons[0].accuracy.second_benchmark_crps",
         "backtest.second_benchmark"),
    ],
)
def test_bad_second_benchmark_values_name_their_field(sample, edit, field, fragment):
    expect_error(mutated(sample, edit), field, fragment)


def test_leaderboard_second_skill_needs_a_second_benchmark(sample):
    def only_rows(d):
        d["backtest"]["second_benchmark"] = None
        for h in d["backtest"]["horizons"]:
            for k in SECOND_ACCURACY:
                h["accuracy"][k] = None
            for r in h["leaderboard"]:
                r["second_p_value"] = None
                r["second_crps_skill"] = None
        d["backtest"]["horizons"][1]["leaderboard"][2]["second_crps_skill"] = 0.01

    expect_error(mutated(sample, only_rows), "backtest.horizons[1].leaderboard[2].second_crps_skill",
                 "backtest.second_benchmark")


def test_sample_uses_every_role_and_members_carry_weights(sample):
    roles = {r["role"] for h in sample["backtest"]["horizons"] for r in h["leaderboard"]}
    assert roles == set(ROLES)
    for block in sample["drivers"]["members"]:
        for m in block["members"]:
            assert m["role"] != "final"
            assert (m["weight"] is not None) == (m["role"] == "member")
