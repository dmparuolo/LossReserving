"""Tests for the warning about paid losses above incurred."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reserving.data_checks import check_paid_against_incurred
from reserving.loader import load_cas_csv, load_triangle_csv

DATA = Path(__file__).parent / "data"


def make_company(early=(500, 1000), late=(900, 1000), newest=(100, 300), future=(150, 300)):
    """Four cells valued at 2002, each given as (paid, incurred).

    With the defaults, paid to date is 900 + 100 = 1,000, so an excess is
    material from 10 (1%).
    """
    rows = [(2001, 1, *early), (2001, 2, *late), (2002, 1, *newest), (2002, 2, *future)]
    columns = ["AccidentYear", "DevelopmentLag", "CumPaidLoss", "IncurredLosses"]
    return pd.DataFrame(rows, columns=columns)


def check(**cells):
    return check_paid_against_incurred(make_company(**cells), 2002)


@pytest.fixture(scope="module")
def warnings_by_company():
    cas = load_cas_csv(DATA / "ppauto.csv")
    return {
        code: check_paid_against_incurred(company, 2007)
        for code, company in cas.groupby("GRCODE")
    }


def test_no_warning_when_paid_is_within_incurred():
    assert check() == []


def test_paid_equal_to_incurred_is_fine():
    assert check(late=(900, 900), newest=(100, 100)) == []


def test_warns_about_excess_at_valuation():
    [warning] = check(late=(900, 850))

    assert "as of 2002" in warning
    assert "by 50 " in warning
    assert "5.0% of paid to date" in warning
    assert "2001" in warning


def test_adds_up_excess_across_accident_years():
    [warning] = check(late=(900, 894), newest=(100, 94))

    # Neither 6 is material alone. Together they are 12, which is 1.2%.
    assert "by 12 " in warning
    assert "2001, 2002" in warning


def test_surplus_in_one_year_does_not_hide_excess_in_another():
    # In total incurred is above paid, but accident year 2002 is not.
    [warning] = check(late=(900, 2000), newest=(100, 50))

    assert "by 50 " in warning


def test_warns_about_excess_in_an_earlier_year():
    [warning] = check(early=(500, 460))

    assert "in 2001" in warning
    assert "by 40 " in warning
    assert "growth factors" in warning


def test_excess_at_valuation_takes_priority_over_an_earlier_one():
    [warning] = check(early=(500, 400), late=(900, 850))

    assert "as of 2002" in warning


@pytest.mark.parametrize(("incurred", "count"), [(891, 0), (890, 1), (889, 1)])
def test_materiality_starts_at_one_percent(incurred, count):
    assert len(check(late=(900, incurred))) == count


def test_negative_losses_are_compared_normally():
    assert len(check(newest=(-100, -200))) == 1


def test_warns_when_paid_to_date_is_zero():
    [warning] = check(late=(0, -50), newest=(0, 0))

    assert "by 50" in warning
    assert "%" not in warning


def test_future_values_are_ignored():
    assert check(future=(9999, 1)) == []


def test_warns_when_incurred_cannot_be_read():
    [warning] = check(late=(900, np.nan))

    assert "could not be checked" in warning


def test_no_check_without_an_incurred_column():
    sample = load_triangle_csv(DATA / "sample_triangle.csv")

    assert check_paid_against_incurred(sample, 10) == []


def test_does_not_change_input():
    data = make_company(late=(900, 850))
    original = data.copy()

    check_paid_against_incurred(data, 2002)

    pd.testing.assert_frame_equal(data, original)


def test_cas_companies_with_excess_at_valuation(warnings_by_company):
    flagged = [c for c, found in warnings_by_company.items() if any("as of" in w for w in found)]

    assert sorted(flagged) == [17884, 19780]


def test_cas_companies_with_excess_only_in_earlier_years(warnings_by_company):
    flagged = [
        c for c, found in warnings_by_company.items() if found and "as of" not in found[0]
    ]

    assert sorted(flagged) == [10783, 11150, 13943, 18380, 34525]


def test_german_mutual_amounts(warnings_by_company):
    [warning] = warnings_by_company[17884]

    # 1,781 + 711 + 551 = 3,043, out of 24,806 paid to date.
    assert "3,043" in warning
    assert "12.3%" in warning
    assert "2004, 2005, 2006" in warning
