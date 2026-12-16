"""Volume-weighted chain ladder, written from first principles.

THE METHOD
    C(i, j) is the cumulative paid loss for accident year i at development lag j.

    Step 1. Growth factor from each lag to the next:

                    sum of C(i, j+1)
            f(j) = ------------------     over years i where BOTH cells are known
                     sum of C(i, j)

    Step 2. Fill each blank from the cell to its left:

            C(i, j+1) = C(i, j) x f(j)

    Step 3. No growth after the last lag (lag 10 in both datasets):

            Ultimate(i) = C(i, 10) x 1.000

    Step 4. Reserve, which is what is still to be paid:

            Reserve(i)    = Ultimate(i) - latest known C(i, j)
            Total reserve = sum of Reserve(i)

A SMALL EXAMPLE TO CHECK BY HAND (valued at 2003)
                lag 1   lag 2   lag 3
        2001      100     150     180
        2002      200     320       .
        2003      400       .       .

        f(1) = (150 + 320) / (100 + 200) = 1.5667     400 is left out: no lag 2 yet
        f(2) = 180 / 150                 = 1.2000     320 is left out: no lag 3 yet

        2002:  320 x 1.2           = 384    reserve  64
        2003:  400 x 1.5667 x 1.2  = 752    reserve 352
                                            total   416

WHEN A FACTOR CANNOT BE CALCULATED (the bottom of the fraction is 0)
    0 / 0   No development was seen. Use 1.000 and return a warning.
    x / 0   There was growth from nothing, so no factor describes it. Raise an
            error instead of making up a number.
    Neither rule applies to a factor that no accident year needs.

ADJUSTMENTS BY THE USER (optional, see Adjustments)
    Exclude (i, j)  Accident year i is left out of f(j), on the top AND bottom
                    of the fraction, and f(j) is recalculated. It is still used
                    in every other factor and is still projected itself.

                    Excluding 2001 from f(1) above gives 320 / 200 = 1.6, so
                    2003 becomes 400 x 1.6 x 1.2 = 768, reserve 368, total 432.

    Type in f(j)    Replaces the calculated f(j), including any exclusions.
                    The zero rules above then no longer apply to that factor.

Negative reserves are not floored at zero. Cumulative paid can fall because of
salvage, subrogation and other recoveries, so a negative reserve can be real.

Nothing is rounded here. Rounding is only done for display.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# The factor from the last lag to ultimate. 1.0 means no further growth.
TAIL_FACTOR = 1.0

# A typed factor above this is taken to be a typing mistake.
MAX_TYPED_FACTOR = 100.0


class ChainLadderError(ValueError):
    """A reserve cannot be calculated honestly from this triangle."""


class FactorError(ChainLadderError):
    """A needed factor cannot be calculated. Typing one in gets round this."""


@dataclass(frozen=True)
class Adjustments:
    """The user's changes to the standard method. Empty means no changes."""

    # (accident year, from lag) pairs to leave out of that lag's factor.
    exclusions: frozenset[tuple[int, int]] = frozenset()
    # {from lag: factor} to use in place of the calculated factor.
    factors: Mapping[int, float] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.exclusions or self.factors)


@dataclass(frozen=True)
class ChainLadderResult:
    """Everything the calculation produced, so that each step can be checked."""

    factors: pd.DataFrame  # One row per lag pair, with the sums behind each factor.
    completed: pd.DataFrame  # The triangle with every blank filled.
    projected: pd.DataFrame  # True where a cell in `completed` is an estimate.
    summary: pd.DataFrame  # One row per accident year.
    total_paid: float
    total_ultimate: float
    total_reserve: float
    warnings: list[str]
    adjustments: Adjustments  # What the user changed to get this result.


def estimate_factors(
    triangle: pd.DataFrame, exclusions: frozenset[tuple[int, int]] = frozenset()
) -> pd.DataFrame:
    """Step 1: calculate the volume-weighted factor for each pair of lags.

    Each excluded (accident year, from lag) pair is left out of that one factor.
    The factor is left as NaN when FromTotal is zero. chain_ladder decides what
    to do about that, because it only matters if the factor is needed.
    """
    rows = []
    lags = list(triangle.columns)

    for from_lag, to_lag in zip(lags, lags[1:]):
        before, after = triangle[from_lag], triangle[to_lag]

        # Use the same accident years on the top and bottom of the fraction.
        # The newest year at from_lag has no to_lag value yet. Including it on
        # the bottom alone would make every factor too small.
        has_both = before.notna() & after.notna()

        # An excluded year comes off both sums for the same reason.
        excluded = [year for year, lag in exclusions if lag == from_lag]
        used = has_both & ~triangle.index.isin(excluded)

        from_total = float(before[used].sum())
        to_total = float(after[used].sum())

        # Dividing the sums is what makes this volume weighted: big years count
        # for more. Averaging each year's own ratio would be a straight average.
        factor = to_total / from_total if from_total != 0 else np.nan

        rows.append((from_lag, to_lag, int(used.sum()), from_total, to_total, factor))

    columns = ["FromLag", "ToLag", "YearsUsed", "FromTotal", "ToTotal", "Factor"]
    return pd.DataFrame(rows, columns=columns).set_index("FromLag")


def link_ratios(triangle: pd.DataFrame) -> pd.DataFrame:
    """Each accident year's own C(i, j+1) / C(i, j), one column per from lag.

    These are the pieces that can be excluded. NaN means there is no pair to
    exclude. Infinity means there is a pair but it starts at zero, so it has no
    ratio. Years without any pair are left out.
    """
    ratios = {}
    for from_lag, to_lag in zip(triangle.columns, triangle.columns[1:]):
        before, after = triangle[from_lag], triangle[to_lag]
        ratio = after / before.where(before != 0)
        ratios[from_lag] = ratio.mask((before == 0) & after.notna(), np.inf)

    table = pd.DataFrame(ratios, index=triangle.index)
    return table[table.notna().any(axis=1)]


def chain_ladder(
    triangle: pd.DataFrame, valuation_year: int, adjustments: Adjustments = Adjustments()
) -> ChainLadderResult:
    """Run all four steps on a triangle made by build_triangle.

    With no adjustments this is the standard method.

    valuation_year must be the year the triangle was built at. It tells the
    model which cells should be known, so that it can reject a triangle with
    future values or with a missing latest payment.
    """
    _check_known_cells(triangle, valuation_year)
    _check_adjustments(triangle, adjustments)

    # The lag each accident year has reached, capped at the last lag. Valued at
    # 2007, year 2005 has reached lag 3 and year 1998 has reached lag 10.
    last_lag = triangle.columns.max()
    latest_lag = pd.Series(
        np.minimum(valuation_year - triangle.index.to_numpy() + 1, last_lag),
        index=triangle.index,
    )

    # Step 1
    factors, warnings = _resolve_factors(
        estimate_factors(triangle, adjustments.exclusions),
        adjustments,
        first_needed_lag=latest_lag.min(),
    )

    # Step 2
    completed = _fill_blanks(triangle, factors["Factor"], latest_lag)

    # Steps 3 and 4
    summary = _summarize(completed, factors["Factor"], latest_lag)

    warnings += _check_amounts_being_projected(summary, last_lag)

    return ChainLadderResult(
        factors=factors,
        completed=completed,
        projected=triangle.isna(),
        summary=summary,
        total_paid=float(summary["PaidToDate"].sum()),
        total_ultimate=float(summary["Ultimate"].sum()),
        total_reserve=float(summary["Reserve"].sum()),
        warnings=warnings,
        adjustments=adjustments,
    )


def _check_known_cells(triangle: pd.DataFrame, valuation_year: int) -> None:
    """Require a value in every past cell and a blank in every future cell."""
    for year, row in triangle.iterrows():
        is_past = year + triangle.columns.to_numpy() - 1 <= valuation_year
        has_value = row.notna().to_numpy()

        if (has_value & ~is_past).any():
            raise ChainLadderError(
                f"Accident year {year} has values from after {valuation_year}. "
                "Future values cannot be used to estimate a reserve."
            )
        # A missing latest value is the dangerous case: projecting from an older
        # one would count payments already made as part of the reserve.
        if (is_past & ~has_value).any() or not is_past.any():
            raise ChainLadderError(
                f"Accident year {year} is missing paid losses that should be "
                f"known by {valuation_year}."
            )


def _check_adjustments(triangle: pd.DataFrame, adjustments: Adjustments) -> None:
    """Refuse a change that would be silently ignored or makes no sense."""
    from_lags = list(triangle.columns[:-1])

    for year, lag in adjustments.exclusions:
        if (
            year not in triangle.index
            or lag not in from_lags
            or pd.isna(triangle.loc[year, lag])
            or pd.isna(triangle.loc[year, lag + 1])
        ):
            raise ChainLadderError(
                f"Accident year {year} cannot be excluded at lag {lag}, "
                "because it has no development there."
            )

    for lag, value in adjustments.factors.items():
        if lag not in from_lags:
            raise ChainLadderError(f"There is no growth factor from lag {lag}.")
        if not 0 < value <= MAX_TYPED_FACTOR:  # Also false for NaN.
            raise ChainLadderError(
                f"The factor for lag {lag} to {lag + 1} must be above 0 "
                f"and at most {MAX_TYPED_FACTOR:g}."
            )


def _resolve_factors(
    factors: pd.DataFrame, adjustments: Adjustments, first_needed_lag: int
) -> tuple[pd.DataFrame, list[str]]:
    """Choose the factor to use at each lag, and apply the zero rules."""
    resolved = factors.copy()
    resolved["Assumed"] = False
    resolved["Manual"] = False
    warnings = []

    for lag, value in adjustments.factors.items():
        resolved.loc[lag, ["Factor", "Manual"]] = [float(value), True]

    # The least developed year needs every factor from its lag onward. Factors
    # before that lag are never used, so problems in them do not matter.
    for lag, row in factors[factors.index >= first_needed_lag].iterrows():
        pair = f"lag {lag} to {int(row['ToLag'])}"

        # A typed factor does not depend on the sums, so cannot fail on them.
        if lag in adjustments.factors:
            continue

        if row["YearsUsed"] == 0:
            if any(excluded_lag == lag for _, excluded_lag in adjustments.exclusions):
                raise ChainLadderError(
                    f"Every accident year is excluded from {pair}. "
                    "Include one again or type in a factor."
                )
            raise FactorError(
                f"No accident year has development from {pair}, "
                "so that growth factor cannot be estimated."
            )

        if row["FromTotal"] == 0:
            if row["ToTotal"] != 0:
                raise FactorError(
                    f"Paid losses grow from a total of 0 to {row['ToTotal']:,.0f} "
                    f"over {pair}, so that growth factor is undefined."
                )
            resolved.loc[lag, ["Factor", "Assumed"]] = [1.0, True]
            warnings.append(
                f"No paid development to learn from over {pair}. "
                "A factor of 1.000 (no growth) was assumed."
            )
        elif row["FromTotal"] < 0 or row["ToTotal"] <= 0:
            warnings.append(
                f"The factor for {pair} is unreliable because it comes from "
                "zero or negative paid totals."
            )

    return resolved, warnings


def _fill_blanks(
    triangle: pd.DataFrame, factor: pd.Series, latest_lag: pd.Series
) -> pd.DataFrame:
    """Step 2: work rightwards from each year's latest known cell."""
    completed = triangle.astype("float64")
    last_lag = triangle.columns.max()

    for year in triangle.index:
        # Each new cell builds on the one just filled, so the factors compound.
        for lag in range(latest_lag[year], last_lag):
            completed.loc[year, lag + 1] = completed.loc[year, lag] * factor[lag]

    return completed


def _summarize(
    completed: pd.DataFrame, factor: pd.Series, latest_lag: pd.Series
) -> pd.DataFrame:
    """Steps 3 and 4: the ultimate and reserve for each accident year."""
    last_lag = completed.columns.max()

    paid_to_date = pd.Series(
        [completed.loc[year, latest_lag[year]] for year in completed.index],
        index=completed.index,
    )

    # Shown for checking: PaidToDate x FactorToUltimate equals Ultimate. It is
    # the product of every factor the year still has ahead of it.
    factor_to_ultimate = pd.Series(
        [factor[factor.index >= lag].prod() * TAIL_FACTOR for lag in latest_lag],
        index=completed.index,
    )

    ultimate = completed[last_lag] * TAIL_FACTOR

    return pd.DataFrame(
        {
            "LatestLag": latest_lag,
            "PaidToDate": paid_to_date,
            "FactorToUltimate": factor_to_ultimate,
            "Ultimate": ultimate,
            "Reserve": ultimate - paid_to_date,
        }
    )


def _check_amounts_being_projected(summary: pd.DataFrame, last_lag: int) -> list[str]:
    """Warn where multiplying by a factor cannot give a sensible answer."""
    developing = summary[summary["LatestLag"] < last_lag]
    warnings = []

    zero = developing.index[developing["PaidToDate"] == 0]
    if len(zero):
        warnings.append(
            f"Accident years {', '.join(map(str, zero))} have zero paid to date. "
            "Chain ladder always gives these a reserve of zero, which may be too low."
        )

    negative = developing.index[developing["PaidToDate"] < 0]
    if len(negative):
        warnings.append(
            f"Accident years {', '.join(map(str, negative))} have negative paid to date. "
            "Their projections are unreliable."
        )

    return warnings
