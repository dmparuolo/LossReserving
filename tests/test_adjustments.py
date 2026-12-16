"""Tests for excluding accident years and typing in factors."""

import csv
import random
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reserving.backtest import backtest, compare
from reserving.chain_ladder import (
    Adjustments,
    ChainLadderError,
    chain_ladder,
    estimate_factors,
    link_ratios,
)
from reserving.loader import load_cas_csv, select_company
from reserving.triangle import build_triangle

DATA = Path(__file__).parent / "data"


@pytest.fixture
def data():
    # Known at 2003          What later happened
    #   100  150  180          100  150  180
    #   200  320    .          200  320  370
    #   400    .    .          400  650  800
    #
    # Standard: f(1) = 47/30, f(2) = 1.2, reserve = 416, actual = 450
    rows = [[100, 150, 180], [200, 320, 370], [400, 650, 800]]
    return pd.DataFrame(
        [(2001 + i, j + 1, float(rows[i][j])) for i in range(3) for j in range(3)],
        columns=["AccidentYear", "DevelopmentLag", "CumPaidLoss"],
    )


@pytest.fixture
def triangle(data):
    return build_triangle(data, 2003)


@pytest.fixture(scope="module")
def cas():
    return load_cas_csv(DATA / "ppauto.csv")


def run(triangle, excluded=(), factors=None):
    return chain_ladder(triangle, 2003, Adjustments(frozenset(excluded), factors or {}))


# Excluding an accident year from one factor


def test_excluding_a_year_recalculates_that_factor(triangle):
    result = run(triangle, excluded=[(2001, 1)])

    # Only 2002 is left: 320 / 200 = 1.6
    assert result.factors.loc[1, "Factor"] == pytest.approx(1.6)
    assert result.factors.loc[1, "YearsUsed"] == 1
    assert result.factors.loc[1, "FromTotal"] == 200
    assert result.factors.loc[1, "ToTotal"] == 320


def test_exclusion_is_still_volume_weighted():
    triangle = pd.DataFrame(
        [[100, 150], [300, 600], [50, 500], [10, np.nan]],
        index=pd.RangeIndex(2001, 2005, name="AccidentYear"),
        columns=pd.RangeIndex(1, 3, name="DevelopmentLag"),
        dtype="float64",
    )

    result = chain_ladder(triangle, 2004, Adjustments(frozenset({(2003, 1)})))

    # (150 + 600) / (100 + 300) = 1.875. A straight average would be 1.75.
    assert result.factors.loc[1, "Factor"] == pytest.approx(1.875)


def test_exclusion_only_affects_the_chosen_lag(triangle):
    # 2001 is still used for lag 2 to 3.
    assert run(triangle, excluded=[(2001, 1)]).factors.loc[2, "Factor"] == pytest.approx(1.2)


def test_exclusion_flows_through_to_the_reserve(triangle):
    result = run(triangle, excluded=[(2001, 1)])

    # 2003: 400 x 1.6 x 1.2 = 768, so reserve 368. 2002 is unchanged at 64.
    assert result.completed.loc[2003, 3] == pytest.approx(768)
    assert result.summary["Reserve"].tolist() == pytest.approx([0, 64, 368])
    assert result.total_reserve == pytest.approx(432)


def test_excluded_year_is_still_projected_itself(triangle):
    result = run(triangle, excluded=[(2002, 1)])

    assert result.summary.loc[2002, "Reserve"] == pytest.approx(64)


def test_estimate_factors_accepts_exclusions(triangle):
    factors = estimate_factors(triangle, frozenset({(2002, 1)}))

    assert factors.loc[1, "Factor"] == pytest.approx(1.5)


def test_excluding_every_year_is_an_error_that_says_what_to_do(triangle):
    with pytest.raises(ChainLadderError, match="excluded.*lag 2 to 3"):
        run(triangle, excluded=[(2001, 2)])


def test_typed_factor_rescues_a_lag_with_every_year_excluded(triangle):
    result = run(triangle, excluded=[(2001, 2)], factors={2: 1.1})

    assert result.factors.loc[2, "Factor"] == 1.1


@pytest.mark.parametrize("cell", [(2003, 1), (2002, 2), (1999, 1), (2001, 3)])
def test_rejects_exclusion_without_a_link_ratio(triangle, cell):
    with pytest.raises(ChainLadderError, match="cannot be excluded"):
        run(triangle, excluded=[cell])


# Typing in a factor


def test_typed_factor_is_used(triangle):
    result = run(triangle, factors={2: 1.25})

    # 2002: 320 x 1.25 - 320 = 80.  2003: 400 x 47/30 x 1.25 - 400 = 383.33
    assert result.summary["Reserve"].tolist() == pytest.approx([0, 80, 383.333333])
    assert result.summary.loc[2002, "FactorToUltimate"] == 1.25
    assert result.factors["Manual"].tolist() == [False, True]


def test_typed_factor_wins_over_exclusion(triangle):
    result = run(triangle, excluded=[(2001, 1)], factors={1: 1.7})

    assert result.factors.loc[1, "Factor"] == 1.7


def test_factor_below_one_is_allowed(triangle):
    assert run(triangle, factors={2: 0.9}).summary.loc[2002, "Reserve"] == pytest.approx(-32)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, 101])
def test_rejects_impossible_factor(triangle, value):
    with pytest.raises(ChainLadderError, match="above 0"):
        run(triangle, factors={1: value})


@pytest.mark.parametrize("lag", [0, 3, 9])
def test_rejects_factor_for_lag_that_does_not_exist(triangle, lag):
    with pytest.raises(ChainLadderError, match="no growth factor"):
        run(triangle, factors={lag: 1.1})


def test_typed_factor_can_rescue_an_undefined_company(cas):
    triangle = build_triangle(select_company(cas, 14885), 2007)

    result = chain_ladder(triangle, 2007, Adjustments(factors={4: 1.0}))

    assert np.isfinite(result.total_reserve)


def test_typed_factor_replaces_the_assumed_factor_warning(cas):
    triangle = build_triangle(select_company(cas, 3131), 2007)

    result = chain_ladder(triangle, 2007, Adjustments(factors={9: 1.01}))

    assert not result.factors.loc[9, "Assumed"]
    assert not any("1.000" in warning for warning in result.warnings)


# The standard method must stay untouched


def test_no_adjustments_matches_standard(triangle):
    standard = chain_ladder(triangle, 2003)

    assert run(triangle).total_reserve == standard.total_reserve
    assert not Adjustments()


@pytest.mark.parametrize(
    "adjustments",
    [Adjustments(frozenset({(2001, 1)})), Adjustments(factors={1: 1.5})],
)
def test_any_adjustment_counts_as_changed(adjustments):
    assert adjustments


def test_adjusting_does_not_change_the_standard_or_the_input(triangle):
    original = triangle.copy()

    run(triangle, excluded=[(2001, 1)], factors={2: 1.5})

    pd.testing.assert_frame_equal(triangle, original)
    assert chain_ladder(triangle, 2003).total_reserve == pytest.approx(416)


# Link ratios: what the user clicks on


def test_link_ratios(triangle):
    ratios = link_ratios(triangle)

    assert ratios.index.tolist() == [2001, 2002]
    assert ratios.columns.tolist() == [1, 2]
    assert ratios.loc[2001].tolist() == pytest.approx([1.5, 1.2])
    assert ratios.loc[2002, 1] == pytest.approx(1.6)
    assert pd.isna(ratios.loc[2002, 2])


def test_link_ratio_from_zero_is_marked_not_blank():
    triangle = pd.DataFrame(
        [[0.0, 5.0]],
        index=pd.Index([2001], name="AccidentYear"),
        columns=pd.Index([1, 2], name="DevelopmentLag"),
    )

    # A pair exists and can be excluded, so it must differ from "no pair".
    assert np.isinf(link_ratios(triangle).loc[2001, 1])


# Is the user's choice better?


def verdict(data, triangle, excluded=(), factors=None):
    standard = backtest(data, chain_ladder(triangle, 2003))
    adjusted = backtest(data, run(triangle, excluded, factors))
    return compare(standard, adjusted)


def test_better_on_both_measures(data, triangle):
    result = verdict(data, triangle, excluded=[(2001, 1)])

    # Total miss 34 -> 18. By year 14 + 48 = 62 -> 14 + 32 = 46.
    assert result.verdict == "better"
    assert result.original_total_miss == pytest.approx(34)
    assert result.adjusted_total_miss == pytest.approx(18)
    assert result.original_year_miss == pytest.approx(62)
    assert result.adjusted_year_miss == pytest.approx(46)


def test_worse_on_both_measures(data, triangle):
    assert verdict(data, triangle, factors={2: 1.0}).verdict == "worse"


def test_mixed_when_errors_by_year_and_in_total_disagree(data, triangle):
    result = verdict(data, triangle, factors={2: 1.3})

    # Total miss 34 -> 60.67 is worse. By year 62 -> 60.67 is better.
    assert result.verdict == "mixed"


def test_same_when_nothing_really_changes(data, triangle):
    assert verdict(data, triangle, factors={2: 1.2}).verdict == "same"


def test_change_smaller_than_a_displayed_unit_is_the_same(data, triangle):
    # Moves each miss by less than 0.5, which would show as no change.
    assert verdict(data, triangle, factors={2: 1.2001}).verdict == "same"


# Random stress test against exact arithmetic


def test_random_adjustments_match_exact_recalculation(cas):
    paid = defaultdict(dict)
    with open(DATA / "ppauto.csv", newline="") as file:
        for row in csv.DictReader(file):
            year, lag = int(row["AccidentYear"]), int(row["DevelopmentLag"])
            if year + lag - 1 <= 2007:
                paid[int(row["GRCODE"])][year, lag] = int(row["CumPaidLoss"])

    rng = random.Random(7)
    triangles = {code: build_triangle(select_company(cas, code), 2007) for code in paid}

    for code, cells in paid.items():
        years = {year for year, _ in cells}
        pairs = sorted((y, d) for y, d in cells if (y, d + 1) in cells)
        for _ in range(8):
            excluded = frozenset(pair for pair in pairs if rng.random() < 0.15)
            typed = {
                lag: rng.randint(900, 1500) / 1000 for lag in range(1, 10) if rng.random() < 0.15
            }

            multiplier = {}
            undefined = set()
            for lag in range(1, 10):
                used = [y for y, d in pairs if d == lag and (y, d) not in excluded]
                before = sum(cells[y, lag] for y in used)
                after = sum(cells[y, lag + 1] for y in used)
                if lag in typed:
                    multiplier[lag] = Fraction(str(typed[lag]))
                elif not used or (before == 0 and after != 0):
                    undefined.add(lag)
                else:
                    multiplier[lag] = Fraction(after, before) if before else Fraction(1)

            adjustments = Adjustments(excluded, typed)
            if any(lag >= 2008 - max(years) for lag in undefined):
                with pytest.raises(ChainLadderError):
                    chain_ladder(triangles[code], 2007, adjustments)
                continue

            expected = Fraction(0)
            for year in years:
                latest = value = Fraction(cells[year, 2008 - year])
                for lag in range(2008 - year, 10):
                    value *= multiplier[lag]
                expected += value - latest

            actual = chain_ladder(triangles[code], 2007, adjustments).total_reserve
            assert actual == pytest.approx(float(expected), abs=1e-4, rel=1e-9), code
