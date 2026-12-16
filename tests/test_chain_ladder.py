"""Chain ladder tests.

Expected values never come from the code under test. They are either
  1. worked out by hand (shown in the comments),
  2. published results for the Taylor-Ashe triangle, or
  3. recalculated from the raw CSV in exact fractions, without pandas.
"""

import csv
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reserving.chain_ladder import ChainLadderError, chain_ladder, estimate_factors
from reserving.loader import load_cas_csv, load_triangle_csv, select_company
from reserving.triangle import build_triangle

DATA = Path(__file__).parent / "data"
_ = np.nan

# Published R ChainLadder output for Taylor-Ashe (GenIns), volume weighted, no tail:
# https://mages.github.io/ChainLadder/reference/MackChainLadder.html
PUBLISHED_FACTORS = [
    3.490607, 1.747333, 1.457413, 1.173852, 1.103824,
    1.086269, 1.053874, 1.076555, 1.017725,
]
PUBLISHED_RESERVES = [
    0, 94634, 469511, 709638, 984889,
    1419459, 2177641, 3920301, 4278972, 4625811,
]
PUBLISHED_TOTAL_RESERVE = 18680855.61
PUBLISHED_TOTAL_ULTIMATE = 53038945.61


def make_triangle(*rows, first_year=2001):
    return pd.DataFrame(
        rows,
        index=pd.RangeIndex(first_year, first_year + len(rows), name="AccidentYear"),
        columns=pd.RangeIndex(1, len(rows[0]) + 1, name="DevelopmentLag"),
        dtype="float64",
    )


@pytest.fixture
def small():
    #          lag 1   lag 2   lag 3
    # 2001       100     150     180
    # 2002       200     320       ?
    # 2003       400       ?       ?
    #
    # factor 1->2 = (150 + 320) / (100 + 200) = 47/30   (400 has no pair)
    # factor 2->3 = 180 / 150 = 6/5                     (320 has no pair)
    #
    # 2002: 320 x 6/5         = 384   reserve =  64
    # 2003: 400 x 47/30 x 6/5 = 752   reserve = 352
    #                                 total   = 416
    return make_triangle([100, 150, 180], [200, 320, _], [400, _, _])


@pytest.fixture(scope="module")
def sample_result():
    data = load_triangle_csv(DATA / "sample_triangle.csv")
    return chain_ladder(build_triangle(data, 10), 10)


@pytest.fixture(scope="module")
def cas():
    return load_cas_csv(DATA / "ppauto.csv")


def run_cas(cas, code):
    return chain_ladder(build_triangle(select_company(cas, code), 2007), 2007)


# Hand-worked example


def test_factors_are_volume_weighted(small):
    factors = estimate_factors(small)

    # A straight average would give (1.5 + 1.6) / 2 = 1.55 for the first one.
    assert factors["Factor"].tolist() == pytest.approx([47 / 30, 6 / 5])


def test_factor_table_shows_the_sums_behind_each_factor(small):
    factors = estimate_factors(small)

    assert factors.index.tolist() == [1, 2]
    assert factors["ToLag"].tolist() == [2, 3]
    assert factors["YearsUsed"].tolist() == [2, 1]
    assert factors["FromTotal"].tolist() == [300, 150]
    assert factors["ToTotal"].tolist() == [470, 180]


def test_fills_every_blank(small):
    completed = chain_ladder(small, 2003).completed

    assert completed.loc[2002, 3] == pytest.approx(384)
    assert completed.loc[2003, 2] == pytest.approx(400 * 47 / 30)
    assert completed.loc[2003, 3] == pytest.approx(752)
    assert completed.notna().all().all()


def test_marks_only_filled_cells_as_projected(small):
    projected = chain_ladder(small, 2003).projected

    assert projected.to_numpy().tolist() == [
        [False, False, False],
        [False, False, True],
        [False, True, True],
    ]


def test_known_cells_are_unchanged(small):
    completed = chain_ladder(small, 2003).completed

    known = small.notna().to_numpy()
    np.testing.assert_array_equal(completed.to_numpy()[known], small.to_numpy()[known])


def test_summary_by_accident_year(small):
    summary = chain_ladder(small, 2003).summary

    assert summary.index.tolist() == [2001, 2002, 2003]
    assert summary["LatestLag"].tolist() == [3, 2, 1]
    assert summary["PaidToDate"].tolist() == [180, 320, 400]
    assert summary["Ultimate"].tolist() == pytest.approx([180, 384, 752])
    assert summary["Reserve"].tolist() == pytest.approx([0, 64, 352])
    assert summary["FactorToUltimate"].tolist() == pytest.approx([1, 1.2, 47 / 30 * 1.2])


def test_totals(small):
    result = chain_ladder(small, 2003)

    assert result.total_paid == 900
    assert result.total_ultimate == pytest.approx(1316)
    assert result.total_reserve == pytest.approx(416)
    assert result.warnings == []


def test_does_not_change_input(small):
    original = small.copy()

    chain_ladder(small, 2003)

    pd.testing.assert_frame_equal(small, original)


# Published benchmark


def test_sample_factors_match_published(sample_result):
    assert sample_result.factors["Factor"].tolist() == pytest.approx(
        PUBLISHED_FACTORS, abs=5e-7
    )


@pytest.mark.parametrize(("year", "expected"), list(enumerate(PUBLISHED_RESERVES, start=1)))
def test_sample_reserve_by_year_matches_published(sample_result, year, expected):
    # The published figures are rounded to whole units.
    assert sample_result.summary.loc[year, "Reserve"] == pytest.approx(expected, abs=0.5)


def test_sample_totals_match_published(sample_result):
    assert sample_result.total_reserve == pytest.approx(PUBLISHED_TOTAL_RESERVE, abs=0.005)
    assert sample_result.total_ultimate == pytest.approx(PUBLISHED_TOTAL_ULTIMATE, abs=0.005)


# No growth after the last lag


def test_no_growth_after_lag_10(sample_result):
    ultimate = sample_result.summary["Ultimate"].to_numpy()

    np.testing.assert_array_equal(ultimate, sample_result.completed[10].to_numpy())


def test_fully_developed_triangle_has_no_reserve():
    result = chain_ladder(make_triangle([100, 150], [200, 260]), 2005)

    assert result.total_reserve == 0
    assert not result.projected.any().any()


# Unusual but valid inputs


def test_falling_losses_give_a_negative_reserve():
    result = chain_ladder(make_triangle([100, 80], [200, _]), 2002)

    assert result.total_reserve == pytest.approx(-40)


def test_single_fully_developed_year_works():
    assert chain_ladder(make_triangle([5, 7, 9]), 2003).total_reserve == 0


def test_no_development_at_all_assumes_factor_of_one_and_warns():
    # Lag 1->2 is 0 -> 0: no evidence of growth, and 0/0 has no value.
    result = chain_ladder(make_triangle([0, 0], [50, _]), 2002)

    assert result.summary.loc[2002, "Reserve"] == 0
    assert result.factors.loc[1, "Factor"] == 1
    assert result.factors.loc[1, "Assumed"]
    assert any("1 to 2" in warning and "1.000" in warning for warning in result.warnings)


def test_estimated_factors_are_not_marked_assumed(small):
    assert not chain_ladder(small, 2003).factors["Assumed"].any()


def test_growth_from_zero_is_an_error():
    # 0 -> 5 is real growth, so neither a factor of 1 nor infinity would be honest.
    with pytest.raises(ChainLadderError, match="1 to 2"):
        chain_ladder(make_triangle([0, 5], [50, _]), 2002)


def test_undefined_factor_that_is_not_needed_is_ignored():
    # Both years are past lag 2, so the 0 -> 5 at lag 1->2 is never used.
    result = chain_ladder(make_triangle([0, 5, 10], [0, 8, _]), 2003)

    assert result.total_reserve == pytest.approx(8)
    assert result.warnings == []
    assert pd.isna(result.factors.loc[1, "Factor"])


def test_warns_when_zero_paid_gets_zero_reserve():
    result = chain_ladder(make_triangle([10, 20], [0, _]), 2002)

    assert result.total_reserve == 0
    assert any("2002" in warning and "zero" in warning for warning in result.warnings)


def test_warns_when_projecting_a_negative_amount():
    result = chain_ladder(make_triangle([10, 20], [-5, _]), 2002)

    assert result.total_reserve == pytest.approx(-5)
    assert any("2002" in warning and "negative" in warning for warning in result.warnings)


@pytest.mark.parametrize("pair", [[-10, -20], [10, -20], [10, 0]])
def test_warns_about_factor_from_non_positive_totals(pair):
    result = chain_ladder(make_triangle(pair, [50, _]), 2002)

    assert any("1 to 2" in warning and "unreliable" in warning for warning in result.warnings)


# Inputs that would give a wrong reserve without any sign of it


def test_rejects_future_values():
    with pytest.raises(ChainLadderError, match="after 2002"):
        chain_ladder(make_triangle([100, 150], [200, 300]), 2001 + 1)


def test_rejects_missing_latest_value():
    with pytest.raises(ChainLadderError, match="2002"):
        chain_ladder(make_triangle([1, 2, 3], [4, _, _]), 2003)


def test_rejects_accident_year_without_data():
    with pytest.raises(ChainLadderError, match="2002"):
        chain_ladder(make_triangle([1, 2, 3], [_, _, _], [4, _, _]), 2003)


def test_rejects_missing_value_inside_triangle():
    with pytest.raises(ChainLadderError, match="2001"):
        chain_ladder(make_triangle([1, _, 3], [4, 5, _]), 2003)


def test_rejects_lag_with_no_pairs_to_learn_from():
    with pytest.raises(ChainLadderError, match="2 to 3"):
        chain_ladder(make_triangle([100, 150, _], [200, _, _]), 2002)


# Real CAS data


def test_every_cas_company_matches_exact_recalculation(cas):
    paid = defaultdict(dict)
    with open(DATA / "ppauto.csv", newline="") as file:
        for row in csv.DictReader(file):
            year, lag = int(row["AccidentYear"]), int(row["DevelopmentLag"])
            if year + lag - 1 <= 2007:
                paid[int(row["GRCODE"])][year, lag] = int(row["CumPaidLoss"])

    refused = []
    for code, cells in paid.items():
        expected = Fraction(0)
        undefined = False
        for year in {year for year, lag in cells}:
            latest = cells[year, min(2008 - year, 10)]
            multiplier = Fraction(1)
            for lag in range(2008 - year, 10):
                pairs = [y for y, d in cells if d == lag and (y, lag + 1) in cells]
                before = sum(cells[y, lag] for y in pairs)
                after = sum(cells[y, lag + 1] for y in pairs)
                if before:
                    multiplier *= Fraction(after, before)
                elif after:
                    undefined = True
            expected += latest * multiplier - latest

        if undefined:
            refused.append(code)
            with pytest.raises(ChainLadderError):
                run_cas(cas, code)
        else:
            actual = run_cas(cas, code).total_reserve
            assert actual == pytest.approx(float(expected), abs=1e-5), code

    assert len(paid) == 143
    assert refused == [14885]


def test_future_outcomes_cannot_affect_the_reserve(cas):
    company = select_company(cas, 43)
    altered = company.copy()
    altered.loc[altered["DevelopmentYear"] > 2007, "CumPaidLoss"] = 999999999

    original = chain_ladder(build_triangle(company, 2007), 2007)
    changed = chain_ladder(build_triangle(altered, 2007), 2007)

    assert original.total_reserve == changed.total_reserve
