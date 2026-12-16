"""The Likely range tab: Mack's result, explained without jargon."""

from collections.abc import Callable

import streamlit as st

from reserving.range_backtest import RangeSummary
from reserving.reference_check import ReferenceCheck
from reserving.uncertainty import LIKELY, relative_error
from ui import charts, state
from ui.formatting import (
    BLANK,
    format_amount,
    format_errors,
    format_range,
    reference_column_config,
    reserve_comparison_config,
)

HIGH_RELATIVE_ERROR = 0.5
ENOUGH_TO_QUOTE = 10
CHECK_DISPLAY = {
    "match": st.success,
    "known difference": st.warning,
    "mismatch": st.error,
    "unavailable": st.info,
}
HOW_IT_WORKS = """
Mack's method looks at how much each accident year's growth differed from the average
factor. The more the years disagreed in the past, the wider the range. It adds up two errors:

- **Process error:** future payments are partly random, even with perfect factors.
- **Estimation error:** the factors are averages of only a few years, so are not perfect.

The range then treats the reserve as lognormal, as Mack suggested. This cannot go below
zero, and has more room above the estimate than below it.

**It assumes** that each lag grows by the same factor on average for every year, that
accident years are independent, and that bigger losses vary more in proportion to their size.

**It does not allow for** growth after the last lag, changes in inflation, law or claim handling,
or chain ladder being the wrong model for the company.

The formulas are written out step by step at the top of `reserving/uncertainty.py`.
"""


def show_range(
    original: state.Version,
    adjusted: state.Version,
    changed: bool,
    calibration: RangeSummary | None,
    check: Callable[[state.Version], ReferenceCheck],
) -> None:
    versions = [("Original", original)]
    if changed:
        versions.append(("Adjusted", adjusted))

    st.markdown("#### In plain terms")
    for column, (name, version) in zip(st.columns(len(versions)), versions, strict=True):
        with column:
            if changed:
                st.markdown(f"**{name}**")
            _explain(version, original)

    if calibration is not None and calibration.companies >= ENOUGH_TO_QUOTE:
        _admit_track_record(calibration)
    if changed and adjusted.result is not None and adjusted.result.adjustments.exclusions:
        st.caption(
            "Excluding unusual years often narrows the range. That does not make the future "
            "more certain, as the same kind of year can happen again."
        )

    ranged = [(name, version) for name, version in versions if _has_range(version)]
    if ranged:
        st.markdown("#### Range chart")
        test = original.test or adjusted.test
        note = "Thick bar: likely range (80%). Thin line: wide range (95%). Dot: best estimate."
        if test is not None:
            note += " Diamond: actual reserve."
        st.caption(note)
        charts.range_chart(ranged, None if test is None else test.actual, "range_chart")

    measured = [(name, version) for name, version in versions if version.uncertainty is not None]
    if measured:
        st.markdown("#### Standard error by accident year")
        st.caption(
            "The total error is not the sum of the years. Some random misses cancel out, "
            "while errors in the shared factors add up."
        )
        table = format_errors(measured, changed)
        st.dataframe(
            table,
            column_config=reserve_comparison_config(table),
            height="content",
            width="content",
            placeholder=BLANK,
        )

    with st.expander("How this works and what it assumes"):
        st.markdown(HOW_IT_WORKS)

    if measured:
        _show_check(measured, check)


def _has_range(version: state.Version) -> bool:
    return version.uncertainty is not None and version.uncertainty.likely is not None


def _explain(version: state.Version, original: state.Version) -> None:
    if version.result is None:
        st.info("There is no reserve, so there is nothing to put a range around.")
        return

    reserve = version.result.total_reserve
    estimate = f"- **Best estimate:** about **{format_amount(reserve)}** is still to be paid."
    uncertainty = version.uncertainty

    if uncertainty is None:
        st.markdown(estimate)
        st.info(f"No likely range. {version.no_uncertainty}")
        if version is not original and _has_range(original):
            place = original.uncertainty.likely.position(reserve)
            st.markdown(
                f"This reserve is {place} the original likely range of "
                f"{format_range(original.uncertainty.likely)}."
            )
        return

    share = relative_error(reserve, uncertainty.standard_error)
    size = "" if share is None else f", which is {share:.1%} of the reserve"
    error = (
        f"- **How far off it could be:** a typical miss is about "
        f"**{format_amount(uncertainty.standard_error)}**{size}. This is the standard error."
    )
    if uncertainty.likely is None:
        st.markdown(f"{estimate}\n{error}")
        st.info(f"No likely range. {uncertainty.no_range}")
        return

    st.markdown(
        f"{estimate}\n{error}\n"
        f"- **Likely range: {format_range(uncertainty.likely)}.** If the method's assumptions "
        "hold, the amount finally paid should land in here about 8 times in 10. It should "
        "land lower 1 time in 10 and higher 1 time in 10.\n"
        f"- **Wide range: {format_range(uncertainty.wide)}.** The same idea for 19 times in 20."
    )
    if version.test is not None:
        actual = version.test.actual
        likely = uncertainty.likely.position(actual)
        wide = uncertainty.wide.position(actual)
        joiner = "and" if (likely == "inside") == (wide == "inside") else "but"
        st.info(
            f"**What happened:** {format_amount(actual)} was actually paid by lag "
            f"{version.result.completed.columns.max()}. That is "
            f"{likely} the likely range {joiner} {wide} the wide range."
        )
    if share is not None and share > HIGH_RELATIVE_ERROR:
        st.warning(
            "The standard error is over half the reserve. The past was too erratic for this "
            "reserve or its range to be relied on."
        )


def _admit_track_record(calibration: RangeSummary) -> None:
    count = calibration.companies
    missed = calibration.below + calibration.above
    st.warning(
        "**Do not read 80% as a promise.** When tested on every company in this file that has a "
        f"range, the likely range held for {calibration.inside_likely} of {count} "
        f"({calibration.inside_likely / count:.0%}) and the wide range for "
        f"{calibration.inside_wide} of {count} ({calibration.inside_wide / count:.0%}). "
        f"Of the {missed} misses, {calibration.below} paid less than the range and "
        f"{calibration.above} paid more. {_lesson(calibration)} "
        "These companies share the same calendar years, so this is one test and not a proof."
    )


def _lesson(calibration: RangeSummary) -> str:
    if calibration.inside_likely < LIKELY * calibration.companies:
        return "Real uncertainty is bigger than Mack's method shows."
    return "In this file the range held at least as often as it should."


def _show_check(
    measured: list[tuple[str, state.Version]],
    check: Callable[[state.Version], ReferenceCheck],
) -> None:
    if not st.toggle("Check against the chainladder package", key="reference_check"):
        return

    for name, version in measured:
        checked = check(version)
        CHECK_DISPLAY[checked.status](f"**{name}:** {checked.note}")
        if checked.table is not None:
            st.dataframe(
                checked.table.round(2),
                column_config=reference_column_config(),
                height="content",
                width="content",
            )
    st.caption(
        "This app does its own math. The package is run only for this comparison, using "
        "Mack's sigma rule and the same exclusions."
    )
