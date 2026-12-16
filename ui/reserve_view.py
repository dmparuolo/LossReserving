"""The Reserve tab."""

import pandas as pd
import streamlit as st

from ui import charts, state
from ui.formatting import (
    BLANK,
    format_completed,
    format_reserve_comparison,
    format_reserves,
    format_triangle,
    reserve_column_config,
    reserve_comparison_config,
    shade_projected,
    triangle_column_config,
)


def show_reserve(
    triangle: pd.DataFrame,
    original: state.Version,
    adjusted: state.Version,
    changed: bool,
    valuation_year: int,
) -> None:
    st.markdown("#### Paid triangle")
    st.caption("Rows are accident years. Columns are development lags.")
    _show_table(format_triangle(triangle))

    last_year = triangle.index.max()
    if last_year < valuation_year:
        st.info(
            f"This company has no accident years after {last_year}. "
            f"Development on its earlier years is shown through {valuation_year}."
        )

    versions = [("Original", original)]
    if changed:
        versions.append(("Adjusted", adjusted))
    results = [version.result for _, version in versions if version.result is not None]
    if not results:
        return

    st.markdown("#### Reserve chart")
    value_range = charts.shared_range(*(result.summary["Reserve"] for result in results))
    for column, (name, version) in zip(st.columns(len(versions)), versions, strict=True):
        with column:
            if changed:
                st.markdown(f"**{name}**")
            if version.result is None:
                st.info(f"No {name.lower()} reserve.")
            else:
                charts.reserve_chart(version.result, name, value_range, f"reserve_{name}")

    st.markdown("#### Completed triangle")
    last_lag = triangle.columns.max()
    note = f"Shaded cells are projected. No growth is assumed after lag {last_lag}."
    if changed:
        note += " Scroll each triangle sideways for the later lags."
    st.caption(note)
    for column, (name, version) in zip(st.columns(len(versions)), versions, strict=True):
        with column:
            if changed:
                st.markdown(f"**{name}**")
            if version.result is None:
                st.info(f"No {name.lower()} projection.")
            else:
                _show_table(format_completed(version.result.completed), version.result.projected)

    st.markdown("#### Reserve by accident year")
    st.caption(
        "Ultimate = paid to date x factor to ultimate. Reserve = ultimate - paid to date. "
        "Rounded rows may differ from the total by a unit or two."
    )
    if changed:
        table = format_reserve_comparison(original.result, adjusted.result)
        config = reserve_comparison_config(table)
    else:
        table = format_reserves(original.result)
        config = reserve_column_config()
    st.dataframe(table, column_config=config, height="content", placeholder=BLANK)


def _show_table(table: pd.DataFrame, projected: pd.DataFrame | None = None) -> None:
    shown = table if projected is None else shade_projected(table, projected)
    st.dataframe(
        shown,
        column_config=triangle_column_config(table),
        height="content",
        placeholder=BLANK,
    )
