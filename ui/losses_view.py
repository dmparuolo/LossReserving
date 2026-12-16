"""The Incurred & IBNR tab."""

import streamlit as st

from reserving.losses import LossBreakdown
from ui import state
from ui.formatting import (
    BLANK,
    format_amount,
    format_losses,
    format_triangle,
    reserve_comparison_config,
    triangle_column_config,
)

DEFINITIONS = """
| | What it means | How it is calculated |
|---|---|---|
| **Incurred loss** | Paid so far, plus what is set aside for claims already reported | \
`IncurLoss − BulkLoss` |
| **Case reserves** | Set aside for reported claims and not yet paid | \
`IncurLoss − BulkLoss − CumPaidLoss` |
| **Implied IBNR** | The part of the reserve that case does not cover: claims not yet \
reported, and growth on those that are | `Total reserve − Case reserves` |
"""


def show_losses(
    losses: LossBreakdown | None,
    original: state.Version,
    adjusted: state.Version,
    changed: bool,
) -> None:
    if losses is None:
        st.info(
            "This file has no incurred or bulk loss columns, so incurred loss, case reserves "
            "and implied IBNR cannot be calculated. "
            "Add IncurLoss and BulkLoss columns to see them."
        )
        return

    st.markdown("#### What these mean")
    st.markdown(DEFINITIONS)
    st.caption(
        "CAS adds the line of business to these column names, such as _B for private "
        "passenger auto. IncurLoss is also accepted as IncurredLosses."
    )

    versions = [("Original", original)]
    if changed:
        versions.append(("Adjusted", adjusted))

    for name, version in versions:
        if version.ibnr is None or version.ibnr.total is None:
            st.info(f"There is no {name.lower()} reserve or case total, so no implied IBNR.")
            continue
        label = f"{name}: total reserve" if changed else "Total reserve"
        st.markdown(
            f"{label} **{format_amount(version.result.total_reserve)}** = "
            f"case reserves **{format_amount(losses.case)}** + "
            f"implied IBNR **{format_amount(version.ibnr.total)}**"
        )

    st.markdown("#### By accident year")
    st.caption("Each year is taken at the latest lag known at the valuation year.")
    table = format_losses(losses, original, adjusted, changed)
    st.dataframe(
        table,
        column_config=reserve_comparison_config(table),
        height="content",
        width="content",
        placeholder=BLANK,
    )

    if _has_negative_ibnr(versions):
        last_lag = losses.incurred_triangle.columns.max()
        st.info(
            "**Negative implied IBNR** means case reserves are bigger than the projected "
            f"reserve. A year already at lag {last_lag} always shows this if it still has case, "
            f"because no growth is assumed after lag {last_lag}. Elsewhere it suggests "
            "that either case is set high or chain ladder is projecting low."
        )
    if (losses.by_year["CaseReserves"] < 0).any():
        st.info(
            "**Negative case reserves** mean paid is above incurred loss. Expected recoveries "
            "can cause this, and so can an error in the data."
        )

    for title, triangle in (
        ("Incurred loss triangle", losses.incurred_triangle),
        ("Case reserve triangle", losses.case_triangle),
    ):
        st.markdown(f"#### {title}")
        shown = format_triangle(triangle)
        st.dataframe(
            shown,
            column_config=triangle_column_config(shown),
            height="content",
            placeholder=BLANK,
        )


def _has_negative_ibnr(versions: list[tuple[str, state.Version]]) -> bool:
    # Half a unit, so rounding noise is not reported as negative.
    return any(
        version.ibnr is not None and bool((version.ibnr.by_year < -0.5).any())
        for _, version in versions
    )
