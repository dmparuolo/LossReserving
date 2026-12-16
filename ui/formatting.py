"""Decide how numbers look on screen without changing their values."""

import re

import numpy as np
import pandas as pd
import streamlit as st

from reserving.chain_ladder import ChainLadderResult
from reserving.losses import LossBreakdown
from reserving.uncertainty import Range

MARKDOWN = re.compile(r"([\\`*_{}\[\]()<>#+!|~$:])")
AUTOMATIC = re.compile(r"(:|@|[Ww]{3})")
INVISIBLE = "\u2060"  # A word joiner, which has no width and allows no line break.
BLANK = ""
TOTAL = "Total"
NOT_APPLICABLE = "n/a"
PROJECTED_STYLE = "background-color: rgba(66, 133, 244, 0.22)"

# Sizes in pixels for the table's font.
CHARACTER_WIDTH = 7
CELL_PADDING = 13
MIN_COLUMN_WIDTH = 60
YEAR_COLUMN_WIDTH = 95


def format_triangle(triangle: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with text column labels, which st.dataframe requires."""
    return triangle.rename(columns=str)


def triangle_column_config(table: pd.DataFrame) -> dict:
    """Show years without separators and losses with thousands separators."""
    # Streamlit's automatic widths can clip the leading digit of a large value,
    # so every column is sized to fit the longest value in the triangle.
    width = column_width(table.stack())
    config = {
        lag: st.column_config.NumberColumn(lag, format="localized", width=width)
        for lag in table.columns
    }
    config["_index"] = st.column_config.NumberColumn(
        "Accident year", format="%d", width=YEAR_COLUMN_WIDTH
    )
    return config


def column_width(values: pd.Series, header: str = "") -> int:
    """Pixels needed for the longest value, and for the header if given."""
    longest = max((len(f"{value:,.10g}") for value in values.dropna()), default=0)
    longest = max(longest, len(header))
    return max(MIN_COLUMN_WIDTH, longest * CHARACTER_WIDTH + CELL_PADDING)


def escape_markdown(text: object) -> str:
    """Show text from a user's file literally.

    Streamlit reads labels as Markdown, so a company name could otherwise load
    a remote image or turn into a formula.
    """
    literal = MARKDOWN.sub(r"\\\1", str(text).replace("\n", " "))
    # Streamlit still finds links, emails and :icons: in escaped text. An
    # invisible character after each trigger stops it.
    return AUTOMATIC.sub(rf"\1{INVISIBLE}", literal)


def format_amount(value: float) -> str:
    """Round to a whole number with separators, never showing "-0"."""
    return f"{round(value):,}"


def signed_amount(value: float) -> str:
    rounded = round(value)
    return f"{rounded:+,}" if rounded else "0"


def signed_percent(value: float | None) -> str:
    return NOT_APPLICABLE if value is None or pd.isna(value) else f"{value:+.1f}%"


def format_completed(completed: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the completed triangle rounded to whole numbers."""
    # Adding 0.0 turns -0.0 into 0.0, which would otherwise display as "-0".
    return format_triangle(completed.round() + 0.0)


def shade_projected(table: pd.DataFrame, projected: pd.DataFrame):
    """Shade the cells that are estimates."""
    mask = projected.to_numpy()
    return table.style.apply(
        lambda _: np.where(mask, PROJECTED_STYLE, ""),
        axis=None,
    )


def format_reserves(result: ChainLadderResult) -> pd.DataFrame:
    """Lay out the reserve by accident year, with a total row."""
    summary = result.summary
    table = pd.DataFrame(
        {
            "Latest lag": summary["LatestLag"].astype("float64"),
            "Paid to date": summary["PaidToDate"],
            "Factor to ultimate": summary["FactorToUltimate"],
            "Ultimate": summary["Ultimate"],
            "Reserve": summary["Reserve"],
        }
    )
    table.index = table.index.astype(str)
    # The total is rounded from the exact sum, not added up from rounded rows.
    table.loc[TOTAL] = [
        np.nan,
        result.total_paid,
        np.nan,
        result.total_ultimate,
        result.total_reserve,
    ]
    amounts = ["Paid to date", "Ultimate", "Reserve"]
    table[amounts] = table[amounts].round() + 0.0
    return table.rename_axis("Accident year")


def reserve_column_config() -> dict:
    return {
        "Latest lag": st.column_config.NumberColumn(format="%d"),
        "Paid to date": st.column_config.NumberColumn(format="localized"),
        "Factor to ultimate": st.column_config.NumberColumn(format="%.6f"),
        "Ultimate": st.column_config.NumberColumn(format="localized"),
        "Reserve": st.column_config.NumberColumn(format="localized"),
    }


def format_reserve_comparison(
    original: ChainLadderResult | None, adjusted: ChainLadderResult | None
) -> pd.DataFrame:
    """Original and adjusted figures next to each other. Either may be missing."""
    known = adjusted if original is None else original

    def by_year(result: ChainLadderResult | None, column: str, total: str) -> pd.Series:
        if result is None:
            return pd.Series(np.nan, index=[*known.summary.index.astype(str), TOTAL])
        values = result.summary[column].astype("float64")
        values.index = values.index.astype(str)
        values.loc[TOTAL] = getattr(result, total)
        return values

    table = pd.DataFrame(
        {
            "Paid to date": by_year(known, "PaidToDate", "total_paid"),
            "Original ultimate": by_year(original, "Ultimate", "total_ultimate"),
            "Adjusted ultimate": by_year(adjusted, "Ultimate", "total_ultimate"),
            "Original reserve": by_year(original, "Reserve", "total_reserve"),
            "Adjusted reserve": by_year(adjusted, "Reserve", "total_reserve"),
        }
    )
    table["Change"] = table["Adjusted reserve"] - table["Original reserve"]
    return (table.round() + 0.0).rename_axis("Accident year")


def reserve_comparison_config(table: pd.DataFrame) -> dict:
    return {
        name: st.column_config.NumberColumn(
            format="localized", width=column_width(values, header=name)
        )
        for name, values in table.items()
    }


def format_range(limits: Range) -> str:
    return f"{format_amount(limits.low)} to {format_amount(limits.high)}"


def _with_total(values: pd.Series, total: float | None) -> pd.Series:
    column = values.astype("float64")
    column.index = column.index.astype(str)
    column.loc[TOTAL] = np.nan if total is None else total
    return column


def format_losses(losses: LossBreakdown, original, adjusted, changed: bool) -> pd.DataFrame:
    """Incurred, case, IBNR and reserve by accident year, with a total row."""
    incurred, case = losses.by_year["IncurredLoss"], losses.by_year["CaseReserves"]
    unknown = pd.Series(np.nan, index=incurred.index)

    columns = {
        "Paid": _with_total(losses.paid_by_year, losses.paid),
        "Case reserves": _with_total(case, losses.case),
        "Incurred loss": _with_total(incurred, losses.incurred),
    }
    versions = [("Original", original), ("Adjusted", adjusted)] if changed else [("", original)]
    # IBNR for both, then reserve for both, so that each pair is side by side.
    for name, version in versions:
        ibnr = version.ibnr
        columns[f"{name} IBNR" if name else "Implied IBNR"] = (
            _with_total(unknown, None) if ibnr is None else _with_total(ibnr.by_year, ibnr.total)
        )
    for name, version in versions:
        result = version.result
        columns[f"{name} reserve" if name else "Reserve"] = (
            _with_total(unknown, None)
            if result is None
            else _with_total(result.summary["Reserve"], result.total_reserve)
        )
    return (pd.DataFrame(columns).round() + 0.0).rename_axis("Accident year")


def format_errors(measured: list, changed: bool) -> pd.DataFrame:
    """Mack's errors by accident year, for each version that has them."""
    columns = {}
    for name, version in measured:
        figures = version.uncertainty
        by_year = figures.by_year
        shown = [
            ("Reserve", by_year["Reserve"], version.result.total_reserve),
            ("Standard error", by_year["StandardError"], figures.standard_error),
        ]
        if not changed:  # The split would make the comparison too wide to read.
            shown += [
                ("Process error", by_year["ProcessError"], figures.process_error),
                ("Estimation error", by_year["EstimationError"], figures.estimation_error),
            ]
        for label, values, total in shown:
            header = f"{name} {label.lower()}" if changed else label
            columns[header] = _with_total(values, total)
    return (pd.DataFrame(columns).round() + 0.0).rename_axis("Accident year")


def reference_column_config() -> dict:
    return {
        name: st.column_config.NumberColumn(format="%,.2f", width=110)
        for name in ("Our reserve", "Package reserve", "Our error", "Package error")
    }
