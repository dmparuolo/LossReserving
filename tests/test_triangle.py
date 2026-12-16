from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reserving.loader import (
    DataValidationError,
    load_cas_csv,
    load_triangle_csv,
    select_company,
)
from reserving.triangle import build_triangle, get_valuation_year

DATA = Path(__file__).parent / "data"


def make_data(*rows):
    return pd.DataFrame(rows, columns=["AccidentYear", "DevelopmentLag", "CumPaidLoss"])


@pytest.fixture(scope="module")
def sample():
    return load_triangle_csv(DATA / "sample_triangle.csv")


@pytest.fixture(scope="module")
def cas():
    return load_cas_csv(DATA / "ppauto.csv")


def test_rows_are_accident_years_and_columns_are_lags():
    data = make_data((2000, 1, 10), (2000, 2, 15), (2001, 1, 20))

    expected = pd.DataFrame(
        [[10.0, 15.0], [20.0, np.nan]],
        index=pd.Index([2000, 2001], name="AccidentYear"),
        columns=pd.Index([1, 2], name="DevelopmentLag"),
    )
    pd.testing.assert_frame_equal(build_triangle(data, 2001), expected)


def test_hides_values_after_valuation_year():
    data = make_data((2000, 1, 10), (2000, 2, 15), (2001, 1, 20), (2001, 2, 999))

    triangle = build_triangle(data, 2001)

    assert pd.isna(triangle.loc[2001, 2])


def test_can_value_at_an_earlier_year():
    data = make_data((2000, 1, 10), (2000, 2, 15), (2001, 1, 20))

    triangle = build_triangle(data, 2000)

    assert triangle.index.tolist() == [2000]
    assert triangle.loc[2000, 1] == 10
    assert pd.isna(triangle.loc[2000, 2])


def test_sorts_years_and_lags_numerically():
    data = make_data((10, 1, 5), (2, 2, 4), (2, 10, 9), (2, 1, 3))

    triangle = build_triangle(data, 11)

    assert triangle.index.tolist() == list(range(2, 11))
    assert triangle.columns.tolist() == list(range(1, 11))


def test_missing_year_and_lag_become_blank():
    triangle = build_triangle(make_data((2000, 1, 10), (2002, 3, 30)), 2004)

    assert triangle.loc[2001].isna().all()
    assert triangle[2].isna().all()


def test_zero_negative_and_unknown_stay_distinct():
    data = make_data((2000, 1, 0), (2000, 2, -5), (2000, 3, np.nan))

    row = build_triangle(data, 2002).loc[2000]

    assert row[1] == 0
    assert row[2] == -5
    assert pd.isna(row[3])


def test_rejects_duplicate_cells():
    with pytest.raises(DataValidationError, match="more than one"):
        build_triangle(make_data((2000, 1, 10), (2000, 1, 12)), 2000)


def test_rejects_multiple_companies_even_without_overlapping_years():
    data = make_data((2000, 1, 10), (2001, 1, 20)).assign(GRCODE=[1, 2])

    with pytest.raises(DataValidationError, match="one company"):
        build_triangle(data, 2001)


@pytest.mark.parametrize("data", [make_data(), make_data((2005, 1, 10))])
def test_rejects_when_nothing_is_observed(data):
    with pytest.raises(DataValidationError, match="No observations"):
        build_triangle(data, 2000)


def test_does_not_change_input():
    data = make_data((2000, 1, 10), (2000, 2, 15))
    original = data.copy()

    build_triangle(data, 2000)

    pd.testing.assert_frame_equal(data, original)


def test_valuation_year_is_latest_accident_year():
    data = make_data((2000, 1, 10), (2001, 1, 20), (2001, 2, 25))

    assert get_valuation_year(data) == 2001


def test_sample_is_a_10_by_10_triangle(sample):
    triangle = build_triangle(sample, get_valuation_year(sample))

    assert triangle.shape == (10, 10)
    for year in range(1, 11):
        known = 11 - year
        assert triangle.loc[year].iloc[:known].notna().all()
        assert triangle.loc[year].iloc[known:].isna().all()


def test_sample_latest_diagonal(sample):
    triangle = build_triangle(sample, 10)

    diagonal = [triangle.loc[year, 11 - year] for year in range(1, 11)]

    assert diagonal == [
        3901463, 5339085, 4909315, 4588268, 3873311,
        3691712, 3483130, 2864498, 1363294, 344014,
    ]


def test_cas_square_becomes_triangle_at_2007(cas):
    triangle = build_triangle(select_company(cas, 43), get_valuation_year(cas))

    assert triangle.shape == (10, 10)
    assert triangle.notna().sum().sum() == 55
    assert triangle.loc[1998, 10] == 39896
    assert triangle.loc[2007, 1] == 83201
    assert pd.isna(triangle.loc[2007, 2])


def test_company_that_stopped_early_keeps_diagonals_through_2007(cas):
    # GRCODE 692 has accident years 1998-2001 only. Valuing it at 2001 would
    # leave 10 cells. Valued at 2007 it has 10 + 9 + 8 + 7 = 34.
    triangle = build_triangle(select_company(cas, 692), get_valuation_year(cas))

    assert triangle.index.tolist() == [1998, 1999, 2000, 2001]
    assert triangle.notna().sum().sum() == 34


def test_every_cas_company_matches_source_without_future_values(cas):
    for code, company in cas.groupby("GRCODE"):
        triangle = build_triangle(company, 2007)
        observed = company[company["DevelopmentYear"] <= 2007]

        assert triangle.notna().sum().sum() == len(observed), code
        for row in observed.itertuples():
            assert triangle.loc[row.AccidentYear, row.DevelopmentLag] == row.CumPaidLoss
