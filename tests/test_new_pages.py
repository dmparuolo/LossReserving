"""Tests for the Incurred & IBNR and Likely range pages."""

from collections import Counter
from importlib.util import find_spec
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from tests.test_interaction import click_ratio, select, type_factors

ROOT = Path(__file__).parents[1]
LOSSES, RANGE = 3, 4


@pytest.fixture
def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()


@pytest.fixture
def company(app):
    select(app, 43)
    return app


def words(node):
    kinds = ("markdown", "caption", "info", "warning", "success", "error")
    return " ".join(box.value for kind in kinds for box in node.get(kind))


def headline(app):
    """What is above the tabs, so seen from every page."""
    inside = Counter(box.value for tab in app.tabs for box in tab.markdown)
    return " ".join((Counter(box.value for box in app.markdown) - inside).elements())


# Seen from every page


def test_every_page_shows_incurred_case_ibnr_and_range(company):
    shown = headline(company)

    for expected in ("1,047,351", "126,516", "117,385", "229,099 to 259,063"):
        assert expected in shown


def test_headline_says_when_the_file_has_no_incurred_losses(app):
    shown = headline(app)

    assert "not in this file" in shown
    assert "Likely range" in shown


def test_headline_follows_a_change_and_keeps_the_original(company):
    click_ratio(company, 1998, 1)
    click_ratio(company, 2002, 1)

    shown = headline(company)

    assert "114,893" in shown and "was 117,385" in shown
    assert "227,584 to 255,550" in shown and "was 229,099 to 259,063" in shown


def test_headline_keeps_the_same_shape_after_a_change(company):
    before = len(company.markdown) - sum(len(tab.markdown) for tab in company.tabs)

    click_ratio(company, 1998, 1)

    assert len(company.markdown) - sum(len(tab.markdown) for tab in company.tabs) == before


# Incurred & IBNR


def test_losses_by_accident_year_add_up(company):
    table = company.tabs[LOSSES].dataframe[0].value

    total = table.loc["Total"]
    assert total["Incurred loss"] == 1047351
    assert total["Case reserves"] == 126516
    assert total["Implied IBNR"] == 117385
    assert total["Reserve"] == 243901
    assert len(table) == 11


def test_losses_page_gives_the_definitions(company):
    shown = words(company.tabs[LOSSES])

    for expected in (
        "IncurLoss − BulkLoss",
        "IncurLoss − BulkLoss − CumPaidLoss",
        "Total reserve − Case reserves",
    ):
        assert expected in shown


def test_losses_page_shows_both_triangles_up_to_the_valuation_year(company):
    tables = company.tabs[LOSSES].dataframe

    assert len(tables) == 3
    for triangle in (tables[1].value, tables[2].value):
        assert triangle.shape == (10, 10)
        assert pd.isna(triangle.loc[2007, "2"])


def test_ibnr_is_side_by_side_after_a_change(company):
    click_ratio(company, 1998, 1)
    click_ratio(company, 2002, 1)

    total = company.tabs[LOSSES].dataframe[0].value.loc["Total"]

    assert total["Original IBNR"] == 117385
    assert total["Adjusted IBNR"] == 114893
    assert total["Case reserves"] == 126516


def test_sample_says_incurred_is_not_available(app):
    assert "no incurred" in words(app.tabs[LOSSES]).lower()
    assert not app.tabs[LOSSES].dataframe


def test_negative_ibnr_is_explained(company):
    # 1998 is fully developed, so whatever case it still holds shows as negative IBNR.
    assert "Negative implied IBNR" in words(company.tabs[LOSSES])


def test_losses_show_without_a_reserve(app):
    select(app, 14885)

    table = app.tabs[LOSSES].dataframe[0].value

    assert table["Incurred loss"].notna().all()
    assert table["Implied IBNR"].isna().all()


# Likely range


def test_range_is_explained_in_plain_words_with_the_companys_numbers(company):
    shown = words(company.tabs[RANGE])

    for expected in ("243,901", "11,703", "4.8%", "229,099 to 259,063", "8 times in 10"):
        assert expected in shown
    assert "221,765 to 267,630" in shown


def test_range_is_compared_to_what_was_paid(company):
    shown = words(company.tabs[RANGE])

    assert "222,267" in shown
    assert "below the likely range" in shown
    assert "inside the wide range" in shown


def test_range_admits_how_often_it_really_held(company):
    warnings = " ".join(box.value for box in company.tabs[RANGE].warning)

    assert "59 of 112" in warnings


def test_sample_range_matches_published_mack_error(app):
    shown = words(app.tabs[RANGE])

    assert "2,447,095" in shown
    assert "actually paid" not in shown


def test_error_table_has_every_year_and_the_total(company):
    table = company.tabs[RANGE].dataframe[0].value

    assert len(table) == 11
    assert table.loc["Total", "Standard error"] == 11703


def test_ranges_are_side_by_side_after_an_exclusion(company):
    click_ratio(company, 1998, 1)
    click_ratio(company, 2002, 1)

    shown = words(company.tabs[RANGE])

    assert "229,099 to 259,063" in shown
    assert "227,584 to 255,550" in shown
    assert "does not make the future more certain" in shown


def test_typed_factor_has_no_range_and_says_why(company):
    type_factors(company, {1: 1.9})

    shown = words(company.tabs[RANGE])

    assert "typed factor" in shown
    assert "the original likely range" in shown
    assert "229,099 to 259,063" in shown


def test_no_variation_gives_a_reason_instead_of_a_range(app):
    select(app, 10049)

    assert "no variation" in words(app.tabs[RANGE])


def test_no_reserve_gives_a_reason_instead_of_a_range(app):
    select(app, 14885)

    assert "no reserve" in words(app.tabs[RANGE]).lower()


@pytest.mark.skipif(find_spec("chainladder") is None, reason="needs chainladder")
def test_page_can_check_itself_against_chainladder(company):
    company.toggle(key="reference_check").set_value(True).run()

    tab = company.tabs[RANGE]
    assert any("matches" in box.value for box in tab.success)
    total = tab.dataframe[-1].value.loc["Total"]
    assert total["Package error"] == total["Our error"] == 11703.38
