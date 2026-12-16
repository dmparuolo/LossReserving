"""Check our reserve and Mack error against the chainladder package.

This is the only module that uses chainladder. It is a development dependency
that checks numbers and never supplies one to the app.

SETTINGS THAT MAKE THE TWO COMPARABLE
    Development(sigma_interpolation="mack")   The package's default is
                                              log-linear, not Mack's rule.
    drop=[(year, age in months)]              The same exclusions.
    Errors read at the last lag               The package adds columns after
                                              it, in which errors can be dropped
                                              to zero. Its total is read there
                                              too, from its two parts.

KNOWN DIFFERENCES (version 0.10.1)
    1. Where exclusions leave one accident year at a lag, the package weights that
    factor's error by the FIRST year's losses, not by the year used, and does
    not carry Mack's sigma rule on to a following single-year lag. This affects
    the error only, so the reserves must match even then.

    2. The package reads a step that ends at exactly zero as missing, so leaves
    it out of the factor. This changes the reserve too. It is only accepted when
    our own method, run without those steps, gives the package's exact figures.
"""

import warnings
from dataclasses import dataclass
from importlib.util import find_spec

import numpy as np
import pandas as pd

from reserving.chain_ladder import (
    Adjustments,
    ChainLadderError,
    ChainLadderResult,
    chain_ladder,
)
from reserving.uncertainty import Uncertainty, UncertaintyUnavailableError, mack

TOTAL = "Total"
RELATIVE_TOLERANCE = 1e-6
ABSOLUTE_TOLERANCE = 1e-3  # Amounts are whole units, so this is immaterial.
MONTHS_PER_LAG = 12
# The package needs real years, so a triangle numbered 1, 2, 3... is shifted.
FIRST_REAL_YEAR = 1900
YEAR_SHIFT = 2000

ONE_YEAR_NOTE = (
    "The reserves match but the error cannot be compared. Your exclusions leave only one "
    "accident year at a lag. There chainladder weights the error by the first accident "
    "year's losses instead of the year actually used. This app follows Mack's formula."
)

ZERO_NOTE = (
    "chainladder treats a paid amount that falls to exactly zero as missing and leaves it out "
    "of the factor. This app keeps it. Leaving those steps out of this app's method gives "
    "the package's exact figures, so that is the whole difference."
)


@dataclass(frozen=True)
class ReferenceCheck:
    status: str  # "match", "known difference", "mismatch" or "unavailable"
    note: str
    table: pd.DataFrame | None


def check_against_chainladder(
    triangle: pd.DataFrame, result: ChainLadderResult, uncertainty: Uncertainty
) -> ReferenceCheck:
    if find_spec("chainladder") is None:
        return ReferenceCheck(
            "unavailable",
            "The chainladder package is not installed. "
            "Install requirements-dev.txt to run this check.",
            None,
        )

    try:
        reserves, errors, total_error = _run_package(triangle, result)
    except Exception as error:  # A third-party failure must not take the page down.
        return ReferenceCheck(
            "unavailable", f"chainladder could not process this triangle: {error}", None
        )

    table = pd.DataFrame(
        {
            "Our reserve": [*result.summary["Reserve"], result.total_reserve],
            "Package reserve": [*reserves, np.nansum(reserves)],
            "Our error": [*uncertainty.by_year["StandardError"], uncertainty.standard_error],
            "Package error": [*errors, total_error],
        },
        index=pd.Index([*triangle.index.astype(str), TOTAL], name="Accident year"),
    )
    # The package shows a zero as a blank, for example a fully developed year.
    # A blank where we have anything other than zero still fails the check.
    blanks_are_zero = ["Package reserve", "Package error"]
    table[blanks_are_zero] = table[blanks_are_zero].fillna(0.0)

    reserves_agree = _agree(table["Our reserve"], table["Package reserve"])
    if reserves_agree and _agree(table["Our error"], table["Package error"]):
        return ReferenceCheck("match", "Every figure matches the chainladder package.", table)

    if reserves_agree and _exclusions_leave_one_year(result, uncertainty):
        return ReferenceCheck("known difference", ONE_YEAR_NOTE, table)
    if _explained_by_zeros(triangle, result, uncertainty, table):
        return ReferenceCheck("known difference", ZERO_NOTE, table)
    return ReferenceCheck(
        "mismatch", "The figures differ from chainladder for no known reason.", table
    )


def _run_package(
    triangle: pd.DataFrame, result: ChainLadderResult
) -> tuple[np.ndarray, np.ndarray, float]:
    import chainladder as cl

    shift = YEAR_SHIFT if triangle.index.min() < FIRST_REAL_YEAR else 0
    known = [
        (str(year + shift), str(year + shift + lag - 1), value)
        for year, row in triangle.iterrows()
        for lag, value in row.items()
        if pd.notna(value)
    ]
    dropped = [
        (str(year + shift), MONTHS_PER_LAG * lag) for year, lag in result.adjustments.exclusions
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Its own warnings about zeros and dates.
        package_triangle = cl.Triangle(
            pd.DataFrame(known, columns=["origin", "development", "paid"]),
            origin="origin",
            development="development",
            columns="paid",
            cumulative=True,
        )
        developed = cl.Development(sigma_interpolation="mack", drop=dropped or None)
        model = cl.MackChainladder().fit(developed.fit_transform(package_triangle))

        years = len(triangle)
        last = triangle.columns.max() - 1
        reserves = np.ravel(model.ibnr_.values[0, 0, :, 0])[:years]
        errors = np.ravel(model.mack_std_err_.values[0, 0, :, last])[:years]
        parts = (model.total_process_risk_, model.total_parameter_risk_)
        total = float(np.hypot(*(np.nan_to_num(part.values[0, 0, 0, last]) for part in parts)))
    return reserves, errors, total


def _agree(ours: pd.Series, package: pd.Series) -> bool:
    return bool(
        np.allclose(
            ours.to_numpy(dtype=float),
            package.to_numpy(dtype=float),
            rtol=RELATIVE_TOLERANCE,
            atol=ABSOLUTE_TOLERANCE,
        )
    )


def _exclusions_leave_one_year(result: ChainLadderResult, uncertainty: Uncertainty) -> bool:
    excluded_lags = {lag for _, lag in result.adjustments.exclusions}
    return any(uncertainty.sigma.loc[lag, "Observations"] == 1 for lag in excluded_lags)


def _explained_by_zeros(
    triangle: pd.DataFrame,
    result: ChainLadderResult,
    uncertainty: Uncertainty,
    table: pd.DataFrame,
) -> bool:
    """True only if leaving out the steps to zero reproduces every package figure."""
    to_zero = frozenset(
        (year, lag)
        for year in triangle.index
        for lag in triangle.columns[:-1]
        if triangle.loc[year, lag + 1] == 0 and triangle.loc[year, lag] != 0
        and pd.notna(triangle.loc[year, lag])
    )
    if not to_zero:
        return False

    valuation_year = int((triangle.index + triangle.notna().sum(axis=1) - 1).max())
    changes = Adjustments(result.adjustments.exclusions | to_zero, result.adjustments.factors)
    try:
        # Our own figures must be right before a difference from them can be explained.
        own = chain_ladder(triangle, valuation_year, result.adjustments)
        if not np.isclose(own.total_reserve, result.total_reserve):
            return False
        if not np.isclose(mack(triangle, own).standard_error, uncertainty.standard_error):
            return False
        without = chain_ladder(triangle, valuation_year, changes)
        expected = mack(triangle, without)
    except (ChainLadderError, UncertaintyUnavailableError):
        return False

    reserves = pd.Series([*without.summary["Reserve"], without.total_reserve])
    errors = pd.Series([*expected.by_year["StandardError"], expected.standard_error])
    return _agree(reserves, table["Package reserve"]) and _agree(errors, table["Package error"])
