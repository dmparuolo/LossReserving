"""The headline above the tabs: the totals, whether a change helped, and Reset."""

import streamlit as st

from reserving.backtest import compare
from reserving.losses import LossBreakdown
from reserving.range_backtest import RangeSummary
from ui import state
from ui.formatting import NOT_APPLICABLE, format_amount, format_range, signed_amount

VERDICTS = {
    "better": (st.success, "Better than the standard method in hindsight."),
    "worse": (st.error, "Worse than the standard method in hindsight."),
    "mixed": (st.warning, "Mixed against the standard method in hindsight."),
    "same": (st.info, "The same as the standard method in hindsight."),
}
# Room for the change under the number, kept when there is none, so that the
# tables below do not jump away from the cursor at the first change.
METRIC_HEIGHT = 134
# A share of only a few companies would look more certain than it is.
ENOUGH_TO_QUOTE = 10
MISS_NOTE = (
    "Better means closer in total or by accident year, and further off in neither. "
    "One known outcome does not prove a choice would forecast better."
)


def show_summary(
    original: state.Version,
    adjusted: state.Version,
    changed: bool,
    losses: LossBreakdown | None,
    calibration: RangeSummary | None,
) -> None:
    # A keyed container, so that the tabs below never move in the page's structure.
    with st.container(key="summary"):
        if changed:
            _show_changed_totals(original, adjusted)
        elif original.result is not None:
            _show_totals(original)
        _show_key_figures(original, adjusted, changed, losses, calibration)

        _show_status(original, adjusted, changed)
        # Always shown, for the same reason as METRIC_HEIGHT.
        st.caption(MISS_NOTE)
        st.button(
            "Reset to standard method",
            key="reset",
            icon=":material/restart_alt:",
            on_click=state.reset,
            disabled=not changed,
        )

        if adjusted.result is not None:
            for warning in adjusted.result.warnings:
                st.warning(warning)


def _show_totals(version: state.Version) -> None:
    totals = {
        "Paid to date": version.result.total_paid,
        "Projected ultimate": version.result.total_ultimate,
        "Total reserve": version.result.total_reserve,
    }
    # Boxes grow to fit their number and wrap on narrow screens. Fixed columns
    # would cut a large reserve short, for example "13,122,...".
    with st.container(horizontal=True):
        for label, value in totals.items():
            st.metric(
                label, format_amount(value), border=True, width="content", height=METRIC_HEIGHT
            )


def _show_key_figures(
    original: state.Version,
    adjusted: state.Version,
    changed: bool,
    losses: LossBreakdown | None,
    calibration: RangeSummary | None,
) -> None:
    """Losses and range, seen from every page. Always three short lines in each column."""
    missing = "not in this file"
    incurred = case = NOT_APPLICABLE
    incurred_note = case_note = ibnr_note = missing
    if losses is not None:
        incurred_note, case_note = "paid + case", "known claims"
        ibnr_note = f"was {_ibnr_text(original)}" if changed else "reserve − case"
        if losses.incurred is not None:
            incurred = format_amount(losses.incurred)
        if losses.case is not None:
            case = format_amount(losses.case)

    range_note = "see Likely range"
    if changed:
        range_note = f"was {_range_text(original)}"
    elif calibration is not None and calibration.companies >= ENOUGH_TO_QUOTE:
        held = calibration.inside_likely / calibration.companies
        range_note = f"held {held:.0%} of the time when tested"

    figures = [
        ("Incurred loss", incurred, incurred_note),
        ("Case reserves", case, case_note),
        ("Implied IBNR", _ibnr_text(adjusted), ibnr_note),
        ("Likely range (80% in theory)", _range_text(adjusted), range_note),
    ]
    # The range is two numbers, so its column is wider.
    for column, (label, value, note) in zip(st.columns([1, 1, 1, 1.8]), figures, strict=True):
        column.markdown(f":small[{label}]  \n**{value}**  \n:small[{note}]")


def _ibnr_text(version: state.Version) -> str:
    if version.ibnr is None or version.ibnr.total is None:
        return NOT_APPLICABLE
    return format_amount(version.ibnr.total)


def _range_text(version: state.Version) -> str:
    if version.uncertainty is None or version.uncertainty.likely is None:
        return NOT_APPLICABLE
    return format_range(version.uncertainty.likely)


def _show_changed_totals(original: state.Version, adjusted: state.Version) -> None:
    before, after = original.result, adjusted.result
    change = None
    if before is not None and after is not None:
        change = f"{signed_amount(after.total_reserve - before.total_reserve)} vs original"

    figures = [
        ("Original reserve", None if before is None else before.total_reserve, None),
        ("Adjusted reserve", None if after is None else after.total_reserve, change),
    ]
    test = original.test or adjusted.test
    if test is not None:
        figures.append(("Actual reserve", test.actual, None))

    with st.container(horizontal=True):
        for label, value, delta in figures:
            shown = NOT_APPLICABLE if value is None else format_amount(value)
            st.metric(
                label,
                shown,
                delta=delta,
                delta_color="off",
                border=True,
                width="content",
                height=METRIC_HEIGHT,
            )


def _show_status(original: state.Version, adjusted: state.Version, changed: bool) -> None:
    if not changed:
        if original.result is None:
            text = f"No chain ladder reserve for this triangle. {original.problem}"
            if original.fixable:
                text += " You can type that factor yourself under Growth factors."
            st.error(text)
        else:
            st.info(
                "Standard method. To compare your own choice, change a factor or exclude "
                "an accident year under **Growth factors**."
            )
    elif adjusted.result is None:
        st.error(f"Your changes give no reserve. {adjusted.problem}")
    elif adjusted.test is None:
        st.info(
            "There are no actual outcomes for this triangle, so the app cannot say whether "
            "your choice is better than the standard method."
        )
    elif original.test is None:
        st.info("The standard method gives no reserve here, so there is nothing to beat.")
    else:
        _show_verdict(original, adjusted)


def _show_verdict(original: state.Version, adjusted: state.Version) -> None:
    result = compare(original.test, adjusted.test)
    show, headline = VERDICTS[result.verdict]

    text = (
        f"**{headline}** "
        f"Total miss {format_amount(result.original_total_miss)} → "
        f"{format_amount(result.adjusted_total_miss)}. "
        f"By-year miss {format_amount(result.original_year_miss)} → "
        f"{format_amount(result.adjusted_year_miss)}."
    )
    if original.test.warnings:
        # A doubtful answer key cannot give a confident verdict.
        show = st.warning
        text += " The actual outcome is itself doubtful (see Backtest), so do not rely on this."

    show(text)
