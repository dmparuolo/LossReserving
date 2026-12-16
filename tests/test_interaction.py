"""Tests for changing factors in the app.

AppTest cannot type in a data editor or click a button inside a table, so
`type_factors` and `click_ratio` send the same widget messages a browser sends.
"""

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from reserving.chain_ladder import Adjustments, chain_ladder
from reserving.loader import load_cas_csv, select_company
from reserving.triangle import build_triangle

ROOT = Path(__file__).parents[1]
CAS_LABEL = "ppauto.csv"
RESERVE, FACTORS, BACKTEST = 0, 1, 2


@pytest.fixture
def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()


@pytest.fixture(scope="module")
def cas():
    return load_cas_csv(ROOT / "tests" / "data" / "ppauto.csv")


@pytest.fixture
def company(app):
    select(app, 43)
    return app


def select(app, code):
    app.sidebar.radio[0].set_value(CAS_LABEL).run()
    app.sidebar.selectbox[0].set_value(code).run()


def send(app, **state):
    """Rerun as if the browser had sent this widget state."""
    tree = app._tree
    original = tree.get_widget_states

    def with_browser_state():
        states = original()
        states.widgets.add(**state)
        return states

    tree.get_widget_states = with_browser_state
    app.run()
    assert not app.exception


def type_factors(app, factors):
    """`factors` is everything typed so far, as {from lag: value}."""
    edits = {str(lag - 1): {"Your factor": value} for lag, value in factors.items()}
    value = {"edited_rows": edits, "added_rows": [], "deleted_rows": []}
    send(app, id=editor(app).proto.id, string_value=json.dumps(value))


def click_ratio(app, year, lag):
    grid = ratio_grid(app)
    column = f"{lag} to {lag + 1}"
    row = grid.value.index.tolist().index(year)
    click = {"row": row, "label": grid.value.loc[year, column]}
    send(
        app,
        id=grid.proto.button_click_widgets[column],
        string_trigger_value={"data": json.dumps(click)},
    )


def editor(app):
    return app.tabs[FACTORS].dataframe[0]


def ratio_grid(app):
    return app.tabs[FACTORS].dataframe[1]


def metrics(node):
    return {metric.label: metric.value for metric in node.metric}


def reset_button(app):
    return app.button(key="reset")


def messages(app):
    boxes = (app.success, app.warning, app.error, app.info)
    return " ".join(box.value for group in boxes for box in group)


def charts(node):
    return [json.loads(chart.proto.spec) for chart in node.get("plotly_chart")]


def expected_reserve(cas, excluded=(), factors=None):
    triangle = build_triangle(select_company(cas, 43), 2007)
    adjustments = Adjustments(frozenset(excluded), factors or {})
    return f"{round(chain_ladder(triangle, 2007, adjustments).total_reserve):,}"


# Before any change


def test_starts_on_standard_method(app):
    assert reset_button(app).disabled
    assert "Adjusted reserve" not in metrics(app)
    assert editor(app).value["Your factor"].isna().all()


def test_ratio_grid_shows_each_years_ratio(company):
    grid = ratio_grid(company).value

    assert grid.index.tolist() == list(range(1998, 2007))
    assert grid.columns.tolist() == [f"{lag} to {lag + 1}" for lag in range(1, 10)]
    assert pd.isna(grid.loc[2006, "2 to 3"])


def test_only_your_factor_can_be_edited(company):
    table = editor(company)
    config = json.loads(table.proto.columns)

    locked = [name for name, column in config.items() if column.get("disabled")]
    # _index is the lag labels, which are editable unless locked.
    assert set(locked) == {"_index", *table.value.columns} - {"Your factor"}
    # Column headers do not render icons, so the code would show as text.
    assert ":material" not in table.proto.columns


# Typing in a factor


def test_typed_factor_updates_the_reserve(company, cas):
    type_factors(company, {1: 1.5})

    shown = metrics(company)
    assert shown["Original reserve"] == "243,901"
    assert shown["Adjusted reserve"] == expected_reserve(cas, factors={1: 1.5})
    assert editor(company).value["Factor used"].iloc[0] == 1.5


def test_several_typed_factors_apply_together(company, cas):
    type_factors(company, {1: 1.5})
    type_factors(company, {1: 1.5, 4: 1.1})

    assert metrics(company)["Adjusted reserve"] == expected_reserve(cas, factors={1: 1.5, 4: 1.1})


def test_clearing_a_factor_returns_to_standard(company):
    type_factors(company, {1: 1.5})
    type_factors(company, {1: None})

    assert reset_button(company).disabled
    assert metrics(company)["Total reserve"] == "243,901"


def test_editor_keeps_its_identity_as_values_change(company):
    before = editor(company).proto.id

    type_factors(company, {1: 1.5})
    click_ratio(company, 1999, 2)

    # A new identity would silently throw away what the user typed.
    assert editor(company).proto.id == before
    assert editor(company).value["Factor used"].iloc[0] == 1.5


def test_factor_too_large_is_refused_not_clamped(company):
    config = json.loads(editor(company).proto.columns)
    # A maximum on the column makes the browser turn 150 into 100 without saying so.
    assert config["Your factor"]["type_config"].get("max_value") is None

    type_factors(company, {1: 150})

    assert "at most 100" in messages(company)


def test_impossible_factor_shows_error_and_keeps_original(company):
    type_factors(company, {1: 0})

    assert "above 0" in messages(company)
    assert metrics(company)["Original reserve"] == "243,901"
    assert metrics(company)["Adjusted reserve"] == "n/a"


# Excluding an accident year


def test_click_excludes_that_year_from_that_factor(company, cas):
    click_ratio(company, 2000, 3)

    assert metrics(company)["Adjusted reserve"] == expected_reserve(cas, excluded=[(2000, 3)])
    assert "block" in ratio_grid(company).value.loc[2000, "3 to 4"]
    assert editor(company).value["Excluded years"].iloc[2] == "2000"


def test_second_click_includes_it_again(company):
    click_ratio(company, 2000, 3)
    click_ratio(company, 2000, 3)

    assert reset_button(company).disabled
    assert "block" not in ratio_grid(company).value.loc[2000, "3 to 4"]


def test_exclusion_survives_a_later_edit(company, cas):
    click_ratio(company, 2000, 3)
    type_factors(company, {5: 1.04})

    expected = expected_reserve(cas, excluded=[(2000, 3)], factors={5: 1.04})
    assert metrics(company)["Adjusted reserve"] == expected


def test_excluding_every_year_explains_what_to_do(company):
    click_ratio(company, 1998, 9)

    assert "type in a factor" in messages(company)
    assert metrics(company)["Original reserve"] == "243,901"


def test_editor_says_where_each_factor_came_from(company):
    click_ratio(company, 2000, 3)
    type_factors(company, {5: 1.04})

    basis = editor(company).value["Basis"].tolist()
    assert [basis[0], basis[2], basis[4]] == ["Calculated", "Recalculated", "Typed"]


# Side by side


def test_reserve_tab_compares_side_by_side(company):
    assert len(charts(company.tabs[RESERVE])) == 1

    type_factors(company, {1: 1.5})

    tab = company.tabs[RESERVE]
    original, adjusted = charts(tab)
    assert original["layout"]["yaxis"]["range"] == adjusted["layout"]["yaxis"]["range"]
    assert len(tab.columns) >= 4

    table = tab.dataframe[-1].value
    assert table.loc["Total", "Original reserve"] == 243901
    change = table.loc["Total", "Adjusted reserve"] - table.loc["Total", "Original reserve"]
    assert table.loc["Total", "Change"] == pytest.approx(change, abs=1)


def test_backtest_tab_compares_side_by_side(company):
    assert len(charts(company.tabs[BACKTEST])) == 1

    type_factors(company, {1: 1.5})

    tab = company.tabs[BACKTEST]
    original, adjusted = charts(tab)
    assert original["layout"]["yaxis"]["range"] == adjusted["layout"]["yaxis"]["range"]
    assert [m.value for m in tab.metric if m.label == "Predicted reserve"][0] == "243,901"
    assert "Adjusted error" in tab.dataframe[0].value


def test_all_company_backtest_stays_on_standard_method(company):
    before = company.tabs[BACKTEST].table[0].value

    type_factors(company, {1: 1.5})

    pd.testing.assert_frame_equal(company.tabs[BACKTEST].table[0].value, before)


# Is it better?


@pytest.mark.parametrize(
    "factor, verdict",
    [
        (1.5, "Worse than the standard method"),
        (1.6, "Mixed against the standard method"),
        (1.7, "Better than the standard method"),
    ],
)
def test_says_whether_the_choice_is_better(company, factor, verdict):
    type_factors(company, {1: factor})

    assert verdict in messages(company)


def test_verdict_is_hedged_when_the_outcome_is_doubtful(app):
    select(app, 17884)

    type_factors(app, {1: 1.5})

    assert not app.success
    assert "do not rely on this" in messages(app)


def test_sample_cannot_be_judged(app):
    type_factors(app, {1: 3.0})

    assert "Adjusted reserve" in metrics(app)
    assert "cannot say whether" in messages(app)


def test_undefined_company_can_be_rescued(app):
    select(app, 14885)

    type_factors(app, {4: 1.0})

    assert metrics(app)["Original reserve"] == "n/a"
    assert metrics(app)["Adjusted reserve"] != "n/a"


# Resetting


def test_reset_clears_factors_and_exclusions(company):
    type_factors(company, {1: 1.5})
    click_ratio(company, 2000, 3)

    reset_button(company).click().run()

    assert reset_button(company).disabled
    assert metrics(company)["Total reserve"] == "243,901"
    assert editor(company).value["Excluded years"].eq("").all()
    assert editor(company).value["Factor used"].iloc[0] != 1.5


def test_can_edit_again_after_reset(company, cas):
    type_factors(company, {1: 1.5})
    reset_button(company).click().run()

    type_factors(company, {2: 1.3})

    assert metrics(company)["Adjusted reserve"] == expected_reserve(cas, factors={2: 1.3})


def test_switching_company_resets_even_when_switching_back(company):
    type_factors(company, {1: 1.5})
    click_ratio(company, 2000, 3)

    company.sidebar.selectbox[0].set_value(1767).run()
    assert reset_button(company).disabled

    company.sidebar.selectbox[0].set_value(43).run()
    assert reset_button(company).disabled
    assert metrics(company)["Total reserve"] == "243,901"


def test_switching_dataset_resets_even_when_switching_back(app):
    type_factors(app, {1: 3.0})

    app.sidebar.radio[0].set_value(CAS_LABEL).run()
    assert reset_button(app).disabled

    app.sidebar.radio[0].set_value("sample_triangle.csv").run()
    assert reset_button(app).disabled


def test_unrelated_rerun_keeps_changes(company):
    type_factors(company, {1: 1.5})

    company.run()

    assert "Adjusted reserve" in metrics(company)
