"""The Growth factors tab, where the user makes changes."""

import numpy as np
import pandas as pd
import streamlit as st

from reserving.chain_ladder import Adjustments, estimate_factors, link_ratios
from ui import state
from ui.formatting import BLANK, YEAR_COLUMN_WIDTH, column_width

EXCLUDED = ":material/block:"
RATIO_WIDTH = 92


def show_factor_editor(
    triangle: pd.DataFrame,
    original: state.Version,
    adjusted: state.Version,
    adjustments: Adjustments,
) -> None:
    # The number of elements in this tab never changes, so the editor keeps its
    # place, and the user's cursor, while values update around it.
    st.markdown("#### Growth factors")
    st.caption(
        "Double-click a cell under **Your factor** to type a factor, then press Enter. "
        "Clear the cell to go back to the calculated one. A typed factor overrides exclusions. "
        "Factor = sum at later lag / sum at earlier lag, over the years used."
    )
    table = _editor_table(triangle, original, adjusted, adjustments)
    st.data_editor(
        table,
        key=state.editor_key(),
        num_rows="fixed",
        disabled=["_index", *(name for name in table.columns if name != state.TYPED_FACTOR)],
        column_config=_editor_columns(triangle),
        height="content",
        placeholder=BLANK,
    )

    st.markdown("#### Exclude an accident year from a factor")
    st.caption(
        "Each button is that year's own growth between two lags. Click one to leave it "
        f"out of that factor's volume-weighted average. {EXCLUDED} marks a year left out. "
        "Click it again to put it back."
    )
    _show_ratio_grid(triangle, adjustments)


def _editor_table(
    triangle: pd.DataFrame,
    original: state.Version,
    adjusted: state.Version,
    adjustments: Adjustments,
) -> pd.DataFrame:
    standard = estimate_factors(triangle)
    current = estimate_factors(triangle, adjustments.exclusions)
    lags = standard.index

    excluded = {lag: [] for lag in lags}
    for year, lag in sorted(adjustments.exclusions):
        excluded[lag].append(str(year))
    has_exclusion = np.array([bool(excluded[lag]) for lag in lags], dtype=bool)

    # The original may have assumed 1.000 where the plain estimate is undefined.
    original_factor = (
        standard["Factor"] if original.result is None else original.result.factors["Factor"]
    )
    recalculated = current["Factor"].where(has_exclusion)

    basis = pd.Series("Calculated", index=lags, dtype="str")
    basis[has_exclusion] = "Recalculated"
    if adjusted.result is not None:
        # Take the factors from the model, so this table cannot disagree with the reserve.
        used = adjusted.result.factors["Factor"]
        basis[adjusted.result.factors["Assumed"]] = "Assumed"
        basis[used.isna()] = "Not needed"
    else:
        used = current["Factor"].copy()
        basis[used.isna()] = "No factor"
    for lag, value in adjustments.factors.items():
        if adjusted.result is None:
            used[lag] = value
        basis[lag] = "Typed"

    # Column names and types must not vary. Streamlit discards typed values if
    # they do. "Your factor" is always blank here, as edits are laid on top.
    table = pd.DataFrame(
        {
            "Original": original_factor,
            "After exclusions": recalculated,
            state.TYPED_FACTOR: np.nan,
            "Factor used": used,
            "Basis": basis,
            "Excluded years": [", ".join(excluded[lag]) for lag in lags],
            "Years used": current["YearsUsed"],
            "Sum at earlier lag": current["FromTotal"],
            "Sum at later lag": current["ToTotal"],
        }
    ).astype(
        {
            "Original": "float64",
            "After exclusions": "float64",
            state.TYPED_FACTOR: "float64",
            "Factor used": "float64",
            "Basis": "str",
            "Excluded years": "str",
            "Years used": "int64",
        }
    )
    table.index = pd.Index([f"{lag} to {lag + 1}" for lag in lags], dtype="str", name="Lags")
    return table


def _editor_columns(triangle: pd.DataFrame) -> dict:
    sums = estimate_factors(triangle)[["FromTotal", "ToTotal"]]
    width = max(92, column_width(sums.stack()))
    return {
        "_index": st.column_config.Column(width=62),
        "Original": st.column_config.NumberColumn(format="%.6f", width=78),
        "After exclusions": st.column_config.NumberColumn(format="%.6f", width=116),
        state.TYPED_FACTOR: st.column_config.NumberColumn(
            format="%.6f",
            width=116,
            min_value=0.0,
            help="Replaces the calculated factor. Leave blank to use the calculation.",
        ),
        "Factor used": st.column_config.NumberColumn(format="%.6f", width=90),
        "Basis": st.column_config.Column(width=94),
        "Excluded years": st.column_config.Column(width=106),
        "Years used": st.column_config.Column(width=80),
        "Sum at earlier lag": st.column_config.NumberColumn(
            "Earlier sum", format="localized", width=width, help="Sum at the earlier lag."
        ),
        "Sum at later lag": st.column_config.NumberColumn(
            "Later sum", format="localized", width=width, help="Sum at the later lag."
        ),
    }


def _show_ratio_grid(triangle: pd.DataFrame, adjustments: Adjustments) -> None:
    ratios = link_ratios(triangle)
    years = tuple(int(year) for year in ratios.index)

    labels = {}
    columns = {
        "_index": st.column_config.NumberColumn(
            "Accident year", format="%d", width=YEAR_COLUMN_WIDTH
        )
    }
    for lag in ratios.columns:
        name = f"{lag} to {lag + 1}"
        labels[name] = [_label(triangle, ratios, year, lag, adjustments) for year in years]

        key = state.widget_key(f"ratio_{lag}")
        columns[name] = st.column_config.ButtonColumn(
            name, width=RATIO_WIDTH, key=key, on_click=_toggle, args=(key, years, int(lag))
        )

    st.dataframe(
        pd.DataFrame(labels, index=ratios.index, dtype="object"),
        column_config=columns,
        height="content",
        placeholder=BLANK,
    )


def _label(
    triangle: pd.DataFrame, ratios: pd.DataFrame, year: int, lag: int, adjustments: Adjustments
) -> str | None:
    ratio = ratios.loc[year, lag]
    if pd.isna(ratio):
        return None
    # A ratio from zero has no value, so show the two amounts.
    text = f"{triangle.loc[year, lag + 1]:,.0f} / 0" if np.isinf(ratio) else f"{ratio:.3f}"
    return f"{EXCLUDED} {text}" if (year, lag) in adjustments.exclusions else text


def _toggle(key: str, years: tuple[int, ...], lag: int) -> None:
    state.toggle_exclusion(years[st.session_state[key]["row"]], lag)
