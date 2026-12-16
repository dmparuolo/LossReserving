"""Backtest tests. Expected values are worked by hand or read straight from the CSV."""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reserving.backtest import BacktestUnavailableError, backtest, backtest_all, summarize
from reserving.chain_ladder import chain_ladder
from reserving.loader import load_cas_csv, load_triangle_csv, select_company
from reserving.triangle import build_triangle

DATA = Path(__file__).parent / "data"


def make_square(*rows, first_year=2001):
    return pd.DataFrame(
        [
            (first_year + i, lag, float(value))
            for i, row in enumerate(rows)
            for lag, value in enumerate(row, start=1)
        ],
        columns=["AccidentYear", "DevelopmentLag", "CumPaidLoss"],
    )


def run(data, valuation_year):
    result = chain_ladder(build_triangle(data, valuation_year), valuation_year)
    return backtest(data, result)


@pytest.fixture
def small():
    # Known at 2003          What later happened
    #   100  150  180          100  150  180
    #   200  320    .          200  320  370
    #   400    .    .          400  650  800
    #
    # Predicted reserves:    0,  64, 352  = 416   (see test_chain_ladder.py)
    # Actual later payments: 0,  50, 400  = 450   (370 - 320, 800 - 400)
    # Error:                 0, +14, -48  = -34
    return make_square([100, 150, 180], [200, 320, 370], [400, 650, 800])


@pytest.fixture(scope="module")
def cas():
    return load_cas_csv(DATA / "ppauto.csv")


@pytest.fixture(scope="module")
def companies(cas):
    return backtest_all(cas, 2007)


@pytest.fixture(scope="module")
def actual_from_csv():
    """Payments after 2007 through lag 10, read without pandas or app code."""
    actual = defaultdict(int)
    with open(DATA / "ppauto.csv", newline="") as file:
        for row in csv.DictReader(file):
            year, lag = int(row["AccidentYear"]), int(row["DevelopmentLag"])
            if lag == 10:
                actual[int(row["GRCODE"])] += int(row["CumPaidLoss"])
            if year + lag - 1 == 2007:
                actual[int(row["GRCODE"])] -= int(row["CumPaidLoss"])
    return actual


# Hand-worked example


def test_compares_each_year(small):
    by_year = run(small, 2003).by_year

    assert by_year["PredictedReserve"].tolist() == pytest.approx([0, 64, 352])
    assert by_year["ActualReserve"].tolist() == [0, 50, 400]
    assert by_year["Error"].tolist() == pytest.approx([0, 14, -48])
    assert by_year["OutcomeYear"].tolist() == [2003, 2004, 2005]


def test_percent_error_is_relative_to_actual(small):
    percent = run(small, 2003).by_year["ErrorPct"]

    assert pd.isna(percent[2001])  # Nothing was left to pay.
    assert percent[2002] == pytest.approx(28)
    assert percent[2003] == pytest.approx(-12)


def test_totals(small):
    test = run(small, 2003)

    assert test.predicted == pytest.approx(416)
    assert test.actual == 450
    assert test.error == pytest.approx(-34)
    assert test.error_pct == pytest.approx(-34 / 450 * 100)
    assert test.warnings == []


def test_outcomes_do_not_change_the_prediction(small):
    altered = small.copy()
    later = altered["AccidentYear"] + altered["DevelopmentLag"] - 1 > 2003
    altered.loc[later, "CumPaidLoss"] = 99999.0

    assert run(altered, 2003).predicted == run(small, 2003).predicted
    assert run(altered, 2003).actual != run(small, 2003).actual


def test_does_not_change_input(small):
    original = small.copy()

    run(small, 2003)

    pd.testing.assert_frame_equal(small, original)


# When a comparison cannot be made, or should not be trusted


def test_unavailable_without_outcomes():
    sample = load_triangle_csv(DATA / "sample_triangle.csv")

    with pytest.raises(BacktestUnavailableError, match="outcome"):
        run(sample, 10)


def test_unavailable_when_one_outcome_is_blank(small):
    small.loc[len(small) - 1, "CumPaidLoss"] = np.nan

    with pytest.raises(BacktestUnavailableError, match="2003"):
        run(small, 2003)


@pytest.mark.parametrize("final", [200, 190])
def test_no_percent_when_actual_is_zero_or_negative(final):
    test = run(make_square([100, 150], [200, final]), 2002)

    assert test.error_pct is None
    assert pd.isna(test.by_year.loc[2002, "ErrorPct"])


def test_warns_when_nothing_moves_after_valuation():
    test = run(make_square([100, 150], [200, 200]), 2002)

    assert any("No paid amount changes" in warning for warning in test.warnings)


def test_warns_about_a_large_fall_in_cumulative_paid():
    test = run(make_square([100, 150], [200, 120]), 2002)

    assert any("2002 in 2003" in warning and "restate" in warning for warning in test.warnings)


def test_small_fall_is_not_flagged():
    assert run(make_square([100, 150], [200, 190]), 2002).warnings == []


def test_immaterial_fall_is_not_flagged():
    # 20 -> 0 is a 100% fall but under 1% of the company's 10,020 paid to date.
    assert run(make_square([5000, 10000], [20, 0]), 2002).warnings == []


def test_fall_before_valuation_is_not_flagged():
    assert run(make_square([100, 50], [200, 210]), 2002).warnings == []


# All CAS companies


def test_every_company_matches_csv(companies, actual_from_csv):
    assert len(companies) == 143
    for code, row in companies.iterrows():
        assert row["Actual"] == actual_from_csv[code], code


def test_every_prediction_is_the_chain_ladder_reserve(cas, companies):
    for code, row in companies.dropna(subset="Predicted").iterrows():
        expected = chain_ladder(build_triangle(select_company(cas, code), 2007), 2007)
        assert row["Predicted"] == expected.total_reserve, code
        assert row["Error"] == pytest.approx(row["Predicted"] - row["Actual"]), code


def test_undefined_company_is_listed_without_a_prediction(companies):
    row = companies.loc[14885]

    assert pd.isna(row["Predicted"])
    assert "undefined" in row["Notes"]


def test_flags_the_four_suspected_restatements(companies):
    flagged = companies.index[companies["Notes"].str.contains("restate")]

    assert sorted(flagged) == [11150, 13595, 17884, 26808]


def test_summary_of_all_companies(companies, actual_from_csv):
    row = summarize(companies).loc["All companies"]

    assert row["Companies"] == 142
    assert row["Actual"] == sum(v for c, v in actual_from_csv.items() if c != 14885)
    assert row["ErrorPct"] == pytest.approx(0.853, abs=0.001)


def test_summary_without_largest_company(companies):
    row = summarize(companies).loc["Excluding the largest (State Farm Mut Grp)"]

    assert row["Companies"] == 141
    assert row["Actual"] == 5483571
    assert row["ErrorPct"] == pytest.approx(9.079, abs=0.001)


def test_median_uses_only_positive_actuals(companies, actual_from_csv):
    errors = [
        abs(row["Predicted"] - actual_from_csv[code]) / actual_from_csv[code] * 100
        for code, row in companies.dropna(subset="Predicted").iterrows()
        if actual_from_csv[code] > 0
    ]

    row = summarize(companies).loc["All companies"]

    assert row["CompaniesInMedian"] == len(errors) == 115
    assert row["MedianAbsErrorPct"] == pytest.approx(statistics.median(errors))
