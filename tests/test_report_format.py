"""Tests for the report's number and time formatting (candle.report.fmt)."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from candle.report import fmt


@pytest.mark.parametrize(
    "value,kwargs,expected",
    [
        (47312.4, {}, "$47,312"),
        (47312.5, {}, "$47,313"),  # half away from zero, not banker's rounding
        (1_234_567.0, {}, "$1,234,567"),
        (999.5, {}, "$999.50"),
        (12.345, {}, "$12.35"),
        (0.012345, {}, "$0.01235"),
        (0.000051234, {}, "$0.00005123"),
        (47312.4, {"sig": 3}, "$47,300"),
        (51_949.0, {"sig": 3}, "$51,900"),
        (123_456.0, {"sig": 3}, "$123,000"),
        (99_960.0, {"sig": 3}, "$100,000"),
        (123.456, {"sig": 3}, "$123"),
        (0.012345, {"sig": 3}, "$0.0123"),
        (None, {}, "—"),
        (float("nan"), {}, "—"),
    ],
)
def test_usd(value, kwargs, expected):
    assert fmt.usd(value, **kwargs) == expected


def test_percentages_and_probabilities():
    assert fmt.pct(0.792) == "79.2%"
    assert fmt.pct(0.5, decimals=0) == "50%"
    assert fmt.signed_pct(0.034) == "+3.4%"
    assert fmt.signed_pct(-0.021) == "−2.1%"
    assert fmt.signed_pct(0.0) == "0.0%"
    assert fmt.signed_pct(-0.00001) == "0.0%"  # never "-0.0%"
    assert fmt.prob(0.523) == "52%"
    assert fmt.prob(0.004) == "<1%"
    assert fmt.prob(0.996) == ">99%"
    assert fmt.prob(0.0) == "0%" and fmt.prob(1.0) == "100%"
    assert fmt.pct(None) == fmt.DASH and fmt.prob(math.nan) == fmt.DASH


def test_counts_and_p_values():
    assert fmt.count(3912) == "3,912"
    assert fmt.count(None) == fmt.DASH
    assert fmt.p_value(0.034) == "p = 0.03"
    assert fmt.p_value(0.0004) == "p < 0.001"
    assert fmt.p_value(0.41) == "p = 0.41"
    assert fmt.p_value(None) == fmt.DASH


def test_times():
    t = datetime(2026, 12, 18, 1, 0, tzinfo=timezone.utc)
    assert fmt.when(t) == "Fri 18 Dec, 01:00 UTC"
    assert fmt.day(t) == "Fri 18 Dec"
    assert fmt.date(t) == "18 Dec 2026"
    assert fmt.iso(t) == "2026-12-18T01:00:00Z"


@pytest.mark.parametrize(
    "hours,expected",
    [(0.2, "12 min"), (0.0, "0 min"), (3.4, "3 h"), (26.0, "1 d 2 h"), (24 * 9 + 0.4, "9 d"), (24 * 40, "40 d")],
)
def test_age(hours, expected):
    assert fmt.age(hours) == expected


@pytest.mark.parametrize(
    "ticks,expected",
    [
        ([80_000, 90_000, 100_000], ["$80K", "$90K", "$100K"]),
        ([92_500, 95_000, 97_500], ["$92.5K", "$95K", "$97.5K"]),
        ([1_000_000, 1_500_000], ["$1M", "$1.5M"]),
        ([2_000, 4_000, 6_000], ["$2,000", "$4,000", "$6,000"]),
        ([0.5, 1.0, 1.5], ["$0.50", "$1.00", "$1.50"]),
        ([0.0002, 0.0004], ["$0.0002", "$0.0004"]),
    ],
)
def test_usd_axis_labels(ticks, expected):
    assert fmt.usd_axis(ticks) == expected
