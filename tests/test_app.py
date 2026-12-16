import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from ui.formatting import format_completed, format_triangle

APP = Path(__file__).parents[1] / "app.py"
CAS_LABEL = "ppauto.csv"


def test_formatting_relabels_without_changing_values():
    triangle = pd.DataFrame([[5.0, 0.0], [-25.0, np.nan]], index=[1998, 1999], columns=[1, 2])

    table = format_triangle(triangle)

    np.testing.assert_array_equal(table.to_numpy(), triangle.to_numpy())
    assert table.index.tolist() == [1998, 1999]
    assert table.columns.tolist() == ["1", "2"]


@pytest.fixture
def app():
    return AppTest.from_file(str(APP), default_timeout=30).run()


def test_app_opens_on_sample_triangle(app):
    assert not app.exception
    table = app.dataframe[0].value
    assert table.shape == (10, 10)
    assert table.loc[1, "10"] == 3901463
    assert pd.isna(table.loc[10, "2"])


def test_app_displays_unknown_values_as_blank(app):
    proto = app.dataframe[0].proto

    assert proto.HasField("placeholder")
    assert proto.placeholder == ""


def test_app_shows_selected_cas_company(app):
    app.sidebar.radio[0].set_value(CAS_LABEL).run()
    app.sidebar.selectbox[0].set_value(43).run()

    assert not app.exception
    table = app.dataframe[0].value
    assert table.loc[1998, "10"] == 39896
    assert pd.isna(table.loc[2007, "2"])


def test_app_renders_every_company(app):
    app.sidebar.radio[0].set_value(CAS_LABEL).run()
    codes = pd.read_csv(Path(__file__).parent / "data" / "ppauto.csv")["GRCODE"].unique()

    for code in codes:
        app.sidebar.selectbox[0].set_value(int(code)).run()
        assert not app.exception, code
        # 14885 is the one company whose reserve is undefined.
        assert bool(app.error) == (code == 14885), code


def test_cas_opens_on_first_company_in_file(app):
    app.sidebar.radio[0].set_value(CAS_LABEL).run()

    # Alphabetical order would open on Adriatic, which has only zero losses.
    assert app.sidebar.selectbox[0].value == 43


def test_columns_are_wide_enough_for_largest_values(app):
    app.sidebar.radio[0].set_value(CAS_LABEL).run()
    app.sidebar.selectbox[0].set_value(1767).run()

    config = json.loads(app.dataframe[0].proto.columns)

    # "10,254,349" needs 81px in the table font. Narrower cells clip the "1".
    for lag in range(1, 11):
        assert (config[str(lag)].get("width") or 0) >= 81


def metrics(app):
    return {metric.label: metric.value for metric in app.metric}


def select(app, code):
    app.sidebar.radio[0].set_value(CAS_LABEL).run()
    app.sidebar.selectbox[0].set_value(code).run()


def test_shows_total_reserve(app):
    assert metrics(app) == {
        "Paid to date": "34,358,090",
        "Projected ultimate": "53,038,946",
        "Total reserve": "18,680,856",
    }


def test_shows_completed_triangle_with_projections_shaded(app):
    completed = app.dataframe[1]

    assert completed.value.shape == (10, 10)
    assert completed.value.notna().all().all()
    # Accident year 10 ultimate = 344,014 paid + 4,625,811 reserve.
    assert completed.value.loc[10, "10"] == 4969825
    assert "background-color" in completed.proto.arrow_data.styler.styles


def test_shows_growth_factors(app):
    factors = app.tabs[1].dataframe[0].value

    assert len(factors) == 9
    assert factors["Factor used"].iloc[0] == pytest.approx(3.490607, abs=5e-7)


def test_shows_reserve_by_year_with_total(app):
    reserves = app.tabs[0].dataframe[-1].value

    assert reserves.index.tolist() == [*map(str, range(1, 11)), "Total"]
    assert reserves.loc["10", "Reserve"] == 4625811
    assert reserves.loc["Total", "Reserve"] == 18680856


def test_total_reserve_follows_selected_company(app):
    sample = metrics(app)["Total reserve"]

    select(app, 43)

    assert metrics(app)["Total reserve"] != sample
    assert metrics(app)["Paid to date"] == "920,835"


def test_undefined_reserve_shows_reason_and_keeps_triangle(app):
    select(app, 14885)

    assert "undefined" in app.error[0].value
    assert len(app.tabs[0].dataframe) == 1
    assert not app.metric


def test_shows_model_warnings(app):
    select(app, 21172)

    assert any("1.000" in warning.value for warning in app.warning)


def test_completed_triangle_never_shows_negative_zero():
    table = format_completed(pd.DataFrame([[-0.2, 10.6]], columns=[1, 2]))

    assert table.to_numpy().tolist() == [[0, 11]]
    assert not np.signbit(table.to_numpy()).any()


def test_has_a_tab_for_each_page(app):
    assert [tab.label for tab in app.tabs] == [
        "Reserve",
        "Growth factors",
        "Backtest",
        "Incurred & IBNR",
        "Likely range",
    ]


def test_backtest_explains_sample_has_no_outcomes(app):
    backtest_tab = app.tabs[2]

    assert "no actual outcome" in backtest_tab.info[0].value
    assert not backtest_tab.dataframe


def test_backtest_totals_for_company(app):
    select(app, 43)

    assert {m.label: m.value for m in app.tabs[2].metric} == {
        "Predicted reserve": "243,901",
        "Actual reserve": "222,267",
        "Error": "+21,634",
        "Error %": "+9.7%",
    }


def test_backtest_by_year_has_total(app):
    select(app, 43)

    table = app.tabs[2].dataframe[0].value

    assert table.index.tolist() == [*map(str, range(1998, 2008)), "Total"]
    assert table.loc["Total", "Actual"] == 222267
    # 214,824 at lag 10 less 83,201 paid by 2007.
    assert table.loc["2007", "Actual"] == 131623


def test_backtest_has_no_percent_for_negative_actual(app):
    select(app, 692)

    assert {m.label: m.value for m in app.tabs[2].metric}["Error %"] == "n/a"


def test_backtest_flags_suspected_restatement(app):
    select(app, 17884)

    assert any("restate" in warning.value for warning in app.tabs[2].warning)


def test_backtest_summarizes_all_companies(app):
    select(app, 43)

    summary = app.tabs[2].table[0].value

    assert summary.loc["Error %", "All companies"] == "+0.9%"
    assert summary.loc["Median absolute error %", "All companies"] == "22.8%"
    assert len(app.tabs[2].dataframe[-1].value) == 143


def test_undefined_company_still_shows_portfolio_backtest(app):
    select(app, 14885)

    assert app.tabs[2].info
    assert app.tabs[2].table


def test_backtest_amount_columns_fit_largest_company(app):
    select(app, 43)

    config = json.loads(app.tabs[2].dataframe[-1].proto.columns)

    # Automatic widths only look at the first rows, and State Farm is near the end.
    for column in ("Predicted", "Actual", "Error"):
        assert (config[column].get("width") or 0) >= 81


def test_warns_when_paid_exceeds_incurred(app):
    select(app, 17884)

    assert any("exceed incurred" in w.value for w in app.warning)


def test_paid_above_incurred_warning_comes_before_the_totals(app):
    select(app, 17884)

    # A reader should see the warning before trusting the number under it.
    kinds = [type(node).__name__ for node in app.main]
    assert kinds.index("Warning") < kinds.index("Metric")


def test_no_paid_above_incurred_warning_for_clean_company(app):
    select(app, 43)

    # The Likely range page has its own warning, so look for this one by its words.
    assert not any("exceed incurred" in w.value for w in app.warning)
