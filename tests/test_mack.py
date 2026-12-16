"""Tests for Mack's standard error and the likely range.

Published figures come from:
    https://mages.github.io/ChainLadder/reference/MackChainLadder.html
    Mack (1993), ASTIN Bulletin 23(2), and Mack (1994), CAS Forum.
"""

import math
import random
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reserving.chain_ladder import Adjustments, ChainLadderError, chain_ladder
from reserving.loader import load_cas_csv, load_triangle_csv, select_company
from reserving.range_backtest import backtest_ranges, summarize_ranges
from reserving.triangle import build_triangle
from reserving.uncertainty import Range, UncertaintyUnavailableError, lognormal_range, mack

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def sample():
    return build_triangle(load_triangle_csv(DATA / "sample_triangle.csv"), 10)


@pytest.fixture(scope="module")
def cas():
    return load_cas_csv(DATA / "ppauto.csv")


def square(rows):
    """Turn rows of known values into a triangle starting in 2001."""
    width = len(rows[0])
    return pd.DataFrame(
        [row + [np.nan] * (width - len(row)) for row in rows],
        index=pd.RangeIndex(2001, 2001 + len(rows), name="AccidentYear"),
        columns=pd.RangeIndex(1, width + 1, name="DevelopmentLag"),
        dtype="float64",
    )


def run(triangle, valuation_year, adjustments=Adjustments()):
    return mack(triangle, chain_ladder(triangle, valuation_year, adjustments))


# Published results


def test_sample_matches_published_total(sample):
    assert run(sample, 10).standard_error == pytest.approx(2447094.86, abs=0.01)


def test_sample_matches_published_accident_years(sample):
    published = [0, 75535, 121699, 133549, 261406, 411010, 558317, 875328, 971258, 1363155]

    assert run(sample, 10).by_year["StandardError"].tolist() == pytest.approx(published, abs=0.5)


def test_exclusions_match_published_five_diagonal_example(sample):
    # R's example gives no weight to cells from calendar years 1 to 5.
    older = frozenset(
        (year, lag)
        for year in sample.index
        for lag in sample.columns[:-1]
        if year + lag <= 10 and year + lag - 1 <= 5
    )

    uncertainty = run(sample, 10, Adjustments(older))

    assert uncertainty.standard_error == pytest.approx(2550023.96, abs=0.01)
    assert uncertainty.by_year.loc[10, "StandardError"] == pytest.approx(1247449, abs=0.5)


# The pieces


def test_total_combines_process_and_estimation_error(sample):
    uncertainty = run(sample, 10)

    combined = math.hypot(uncertainty.process_error, uncertainty.estimation_error)
    assert uncertainty.standard_error == pytest.approx(combined)


def test_total_is_more_than_independent_years(sample):
    uncertainty = run(sample, 10)

    # The years share the same estimated factors, so their errors move together.
    assert uncertainty.standard_error > math.sqrt((uncertainty.by_year["StandardError"] ** 2).sum())


def test_last_sigma_uses_macks_rule(sample):
    sigma = run(sample, 10).sigma

    a, b = sigma.loc[7, "SigmaSquared"], sigma.loc[8, "SigmaSquared"]
    assert sigma.loc[9, "SigmaSquared"] == pytest.approx(min(b * b / a, a, b))
    assert sigma["Estimated"].tolist() == [False] * 8 + [True]


def test_two_single_year_lags_in_a_row_are_both_estimated(sample):
    sigma = run(sample, 10, Adjustments(frozenset({(1, 8)}))).sigma

    assert sigma.loc[[8, 9], "Estimated"].all()
    # Treating the second as zero would make the range too narrow.
    assert sigma.loc[9, "SigmaSquared"] > 0


def test_scaling_losses_scales_the_error(sample):
    assert run(sample * 10, 10).standard_error == pytest.approx(10 * 2447094.86, abs=0.2)


def test_does_not_change_the_reserve(sample):
    result = chain_ladder(sample, 10)
    before = result.summary.copy()

    mack(sample, result)

    pd.testing.assert_frame_equal(result.summary, before)


# The range


def test_lognormal_range_matches_macks_example():
    # Mack (1994): with an error equal to the reserve, the 90th percentile is 2.05 x reserve.
    assert lognormal_range(1.0, 1.0, 0.80).high == pytest.approx(2.05, abs=0.01)


def test_lognormal_range_keeps_the_mean_and_error():
    low, high = lognormal_range(1000.0, 100.0, 0.80)

    spread = math.sqrt(math.log(1.01))
    middle = math.log(1000) - spread**2 / 2
    assert low == pytest.approx(math.exp(middle - 1.2815515655 * spread))
    assert high == pytest.approx(math.exp(middle + 1.2815515655 * spread))


def test_sample_ranges(sample):
    uncertainty = run(sample, 10)

    assert 0 < uncertainty.wide.low < uncertainty.likely.low < 18680856
    assert 18680856 < uncertainty.likely.high < uncertainty.wide.high


def test_lower_end_is_never_negative():
    assert lognormal_range(100.0, 150.0, 0.95).low > 0


# When Mack's method does not apply


def test_typed_factor_has_no_error(sample):
    with pytest.raises(UncertaintyUnavailableError, match="typed"):
        run(sample, 10, Adjustments(factors={1: 3.0}))


def test_growth_from_zero_has_no_error():
    triangle = square([[0, 5, 6, 7], [10, 20, 24], [10, 22], [10]])

    with pytest.raises(UncertaintyUnavailableError, match="zero or below"):
        run(triangle, 2004)


def test_negative_amount_being_projected_has_no_error():
    triangle = square([[10, 20, 24, 25], [10, 22, 25], [10, 21], [-5]])

    with pytest.raises(UncertaintyUnavailableError, match="negative"):
        run(triangle, 2004)


def test_too_little_history_has_no_error():
    with pytest.raises(UncertaintyUnavailableError, match="too little"):
        run(square([[100, 150, 180], [200, 320], [400]]), 2003)


def test_zero_to_zero_is_not_counted_as_an_observation():
    with_zero = square([[10, 20, 24, 25], [10, 22, 25], [0, 0], [10]])
    without = run(with_zero, 2004, Adjustments(frozenset({(2003, 1)})))

    assert run(with_zero, 2004).standard_error == pytest.approx(without.standard_error)


def test_no_range_without_any_variation():
    triangle = square([[10, 20, 30, 30], [10, 20, 30], [10, 20], [10]])

    uncertainty = run(triangle, 2004)

    assert uncertainty.likely is None
    assert "does not mean" in uncertainty.no_range


def test_no_range_around_a_negative_reserve():
    triangle = square([[100, 90, 85, 84], [100, 88, 84], [100, 91], [100]])

    uncertainty = run(triangle, 2004)

    assert uncertainty.standard_error > 0
    assert uncertainty.likely is None
    assert "above zero" in uncertainty.no_range


def test_no_range_when_the_reserve_would_fall_outside_it(cas):
    data = backtest_ranges(cas, 2007)

    ranged = data.dropna(subset=["Low"])
    assert ((ranged["Low"] <= ranged["Reserve"]) & (ranged["Reserve"] <= ranged["High"])).all()


# An independent implementation: the closed forms in Mack's paper, in exact fractions


def closed_form(cells, valuation_year, last_lag, exclusions):
    """Mack (1993) Theorem 3 and its corollary, sharing no code with the app."""
    years = sorted({year for year, _ in cells})
    factor, sigma, total = {}, {}, {}
    for lag in range(1, last_lag):
        used = [
            (cells[year, lag], cells[year, lag + 1])
            for year in years
            if (year, lag + 1) in cells and (year, lag) not in exclusions
        ]
        if not used:
            return None
        total[lag] = sum(x for x, _ in used)
        factor[lag] = Fraction(sum(y for _, y in used), total[lag])
        if len(used) > 1:
            squares = sum(x * (Fraction(y, x) - factor[lag]) ** 2 for x, y in used)
            sigma[lag] = squares / (len(used) - 1)
        elif lag > 2:
            a, b = sigma[lag - 2], sigma[lag - 1]
            sigma[lag] = min(b * b / a, a, b) if a else Fraction(0)
        else:
            return None

    start = {year: min(valuation_year - year + 1, last_lag) for year in years}
    projected = {}
    for year in years:
        value = Fraction(cells[year, start[year]])
        for lag in range(start[year], last_lag + 1):
            projected[year, lag] = value
            if lag < last_lag:
                value *= factor[lag]

    error = {
        year: projected[year, last_lag] ** 2
        * sum(
            sigma[lag]
            / factor[lag] ** 2
            * (Fraction(1) / projected[year, lag] + Fraction(1, total[lag]))
            for lag in range(start[year], last_lag)
        )
        for year in years
    }
    overall = sum(error.values())
    for position, year in enumerate(years):
        later = sum(projected[other, last_lag] for other in years[position + 1 :])
        shared = sum(
            2 * sigma[lag] / factor[lag] ** 2 / total[lag] for lag in range(start[year], last_lag)
        )
        overall += projected[year, last_lag] * later * shared
    return math.sqrt(overall), [math.sqrt(error[year]) for year in years]


def test_matches_the_papers_closed_forms_under_random_exclusions(cas):
    rng = random.Random(13)
    checked = 0
    for code, company in cas.groupby("GRCODE"):
        triangle = build_triangle(company, 2007)
        cells = {
            (year, lag): int(value)
            for year, row in triangle.iterrows()
            for lag, value in row.items()
            if pd.notna(value)
        }
        # The closed forms divide by every cell, so need all of them above zero.
        if min(cells.values()) <= 0:
            continue
        pairs = sorted((year, lag) for year, lag in cells if (year, lag + 1) in cells)
        for share in (0, 0.07, 0.15):
            excluded = frozenset(pair for pair in pairs if rng.random() < share)
            expected = closed_form(cells, 2007, 10, excluded)
            if expected is None:
                continue
            try:
                actual = run(triangle, 2007, Adjustments(excluded))
            except (ChainLadderError, UncertaintyUnavailableError):
                pytest.fail(f"{code} {sorted(excluded)} should have a standard error")
            # A tiny sigma loses digits in floating point, hence the absolute part.
            assert actual.standard_error == pytest.approx(expected[0], rel=1e-6, abs=1e-4), code
            assert actual.by_year["StandardError"].tolist() == pytest.approx(
                expected[1], rel=1e-6, abs=1e-4
            ), code
            checked += 1

    assert checked > 150


# Does the range hold in real life?


def test_ranges_backtested_on_every_company(cas):
    companies = backtest_ranges(cas, 2007)
    summary = summarize_ranges(companies)

    assert len(companies) == 143
    ranged = companies.dropna(subset=["Low"])
    inside = ((ranged["Low"] <= ranged["Actual"]) & (ranged["Actual"] <= ranged["High"])).sum()
    assert summary.companies == len(ranged)
    assert summary.inside_likely == inside
    assert summary.inside_likely + summary.below + summary.above == summary.companies
    # A stable fact about this file: the textbook 80% range is too narrow.
    assert inside / len(ranged) < 0.6


def test_range_backtest_cannot_see_outcomes(cas):
    company = select_company(cas, 43)
    changed = company.copy()
    future = changed["AccidentYear"] + changed["DevelopmentLag"] - 1 > 2007
    changed.loc[future, "CumPaidLoss"] *= 3

    before, after = backtest_ranges(company, 2007), backtest_ranges(changed, 2007)

    pd.testing.assert_frame_equal(before[["Low", "High"]], after[["Low", "High"]])


def test_range_says_where_an_amount_falls():
    likely = Range(10.0, 20.0)

    assert [likely.position(x) for x in (9, 10, 15, 20, 21)] == [
        "below",
        "inside",
        "inside",
        "inside",
        "above",
    ]
