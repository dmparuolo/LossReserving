"""Display backtest results. All of the math is in reserving/backtest.py."""

import numpy as np
import pandas as pd
import streamlit as st

from reserving.backtest import BacktestResult
from ui import charts, state
from ui.formatting import (
    BLANK,
    NOT_APPLICABLE,
    TOTAL,
    column_width,
    escape_markdown,
    format_amount,
    signed_amount,
    signed_percent,
)

# In pixels, enough for "13,458,704" and "+1030.8%". Automatic widths only
# look at the first rows, so they clip the biggest companies further down.
AMOUNT_WIDTH = 84
PERCENT_WIDTH = 76


def show_backtest(
    original: state.Version, adjusted: state.Version, changed: bool, valuation_year: int
) -> None:
    versions = [("Original", original)]
    if changed:
        versions.append(("Adjusted", adjusted))

    tests = [version.test for _, version in versions if version.test is not None]
    if not tests:
        st.info(original.untestable)
        return

    by_year = tests[0].by_year
    last_outcome = by_year["OutcomeYear"].max()
    last_lag = last_outcome - by_year.index.max() + 1
    st.caption(
        f"The reserve uses only data known in {valuation_year}. It is compared here with "
        f"what was then paid through lag {last_lag} (outcomes up to {last_outcome}). "
        "A positive error means too much was reserved."
    )
    for warning in tests[0].warnings:
        st.warning(warning)

    for column, (name, version) in zip(st.columns(len(versions)), versions, strict=True):
        with column:
            if changed:
                st.markdown(f"**{name}**")
            if version.test is None:
                st.info(version.untestable)
            else:
                _show_totals(version.test)

    st.markdown("#### Predicted vs actual by accident year")
    value_range = charts.shared_range(
        *(test.by_year["PredictedReserve"] for test in tests), tests[0].by_year["ActualReserve"]
    )
    for column, (name, version) in zip(st.columns(len(versions)), versions, strict=True):
        with column:
            if changed:
                st.markdown(f"**{name}**")
            if version.test is not None:
                charts.backtest_chart(version.test, name, value_range, f"backtest_{name}")

    if changed:
        table = _format_comparison(original.test, adjusted.test)
        config = {
            name: st.column_config.NumberColumn(
                format="localized", width=column_width(values, header=name)
            )
            for name, values in table.items()
        }
    else:
        table = _format_by_year(original.test)
        config = _comparison_columns(table)
    config["Outcome year"] = st.column_config.NumberColumn(format="%d")
    st.dataframe(table, column_config=config, height="content", placeholder=BLANK)


def show_portfolio_backtest(companies: pd.DataFrame, summary: pd.DataFrame) -> None:
    if summary.empty:
        return
    st.markdown("#### All companies, standard method")
    st.caption(
        "Your changes apply to one company, so they do not affect this section. "
        "The combined error is dominated by the largest company and lets errors cancel. "
        "The median shows a typical company. It leaves out companies whose actual "
        "reserve was zero or negative, because a percentage means nothing for them. "
        "Companies with doubtful outcomes are flagged in Notes but still counted."
    )
    st.table(_format_summary(summary))

    with st.expander("Results for every company"):
        table = companies.sort_values("Company").rename(columns={"ErrorPct": "Error %"})
        amounts = ["Predicted", "Actual", "Error"]
        table[amounts] = table[amounts].round() + 0.0
        st.dataframe(
            table,
            column_config={
                "_index": st.column_config.NumberColumn("GRCODE", format="%d", width=68),
                "Company": st.column_config.TextColumn(width=170),
                "Notes": st.column_config.TextColumn(width="large"),
                **_comparison_columns(table),
            },
            placeholder=BLANK,
        )


def _show_totals(test: BacktestResult) -> None:
    totals = {
        "Predicted reserve": format_amount(test.predicted),
        "Actual reserve": format_amount(test.actual),
        "Error": signed_amount(test.error),
        "Error %": signed_percent(test.error_pct),
    }
    with st.container(horizontal=True):
        for label, value in totals.items():
            st.metric(label, value, border=True, width="content")


def _comparison_columns(table: pd.DataFrame) -> dict:
    amounts = {
        name: st.column_config.NumberColumn(
            format="localized", width=max(AMOUNT_WIDTH, column_width(table[name]))
        )
        for name in ("Predicted", "Actual", "Error")
    }
    return {
        **amounts,
        "Error %": st.column_config.NumberColumn(format="%+.1f%%", width=PERCENT_WIDTH),
    }


def _format_by_year(test: BacktestResult) -> pd.DataFrame:
    by_year = test.by_year
    table = pd.DataFrame(
        {
            "Outcome year": by_year["OutcomeYear"].astype("float64"),
            "Predicted": by_year["PredictedReserve"],
            "Actual": by_year["ActualReserve"],
            "Error": by_year["Error"],
            "Error %": by_year["ErrorPct"],
        }
    )
    table.index = table.index.astype(str)
    total_percent = np.nan if test.error_pct is None else test.error_pct
    table.loc[TOTAL] = [np.nan, test.predicted, test.actual, test.error, total_percent]

    amounts = ["Predicted", "Actual", "Error"]
    table[amounts] = table[amounts].round() + 0.0
    return table.rename_axis("Accident year")


def _format_comparison(
    original: BacktestResult | None, adjusted: BacktestResult | None
) -> pd.DataFrame:
    known = adjusted if original is None else original

    def by_year(test: BacktestResult | None, column: str, total: str | None) -> list[float]:
        if test is None:
            return [np.nan] * (len(known.by_year) + 1)
        return [*test.by_year[column], np.nan if total is None else getattr(test, total)]

    table = pd.DataFrame(
        {
            "Outcome year": by_year(known, "OutcomeYear", None),
            "Actual": by_year(known, "ActualReserve", "actual"),
            "Original predicted": by_year(original, "PredictedReserve", "predicted"),
            "Adjusted predicted": by_year(adjusted, "PredictedReserve", "predicted"),
            "Original error": by_year(original, "Error", "error"),
            "Adjusted error": by_year(adjusted, "Error", "error"),
        },
        index=[*known.by_year.index.astype(str), TOTAL],
        dtype="float64",
    )
    return (table.round() + 0.0).rename_axis("Accident year")


def _format_summary(summary: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            escape_markdown(group): {
                "Companies with a reserve": format_amount(row["Companies"]),
                "Predicted reserve": format_amount(row["Predicted"]),
                "Actual reserve": format_amount(row["Actual"]),
                "Error": signed_amount(row["Error"]),
                "Error %": signed_percent(row["ErrorPct"]),
                "Median absolute error %": (
                    NOT_APPLICABLE
                    if pd.isna(row["MedianAbsErrorPct"])
                    else f"{row['MedianAbsErrorPct']:.1f}%"
                ),
                "Companies in median": format_amount(row["CompaniesInMedian"]),
            }
            for group, row in summary.iterrows()
        }
    )
