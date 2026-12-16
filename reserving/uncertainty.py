"""Mack's standard error for the chain ladder reserve, written from first principles.

SOURCES
    Mack (1993), "Distribution-free calculation of the standard error of chain
    ladder reserve estimates", ASTIN Bulletin 23(2): Theorem 3 and its corollary.
    Mack (1994), "Measuring the variability of chain ladder reserve estimates",
    CAS Forum: the lognormal range.

WHAT MACK ASSUMES
    1. Each year grows by the same factor f(j) on average from lag j to j+1.
    2. Accident years are independent of each other.
    3. The variance of C(i, j+1), given C(i, j), is sigma2(j) x C(i, j).

    Nothing else is allowed for: not tail growth after lag 10, not inflation or
    law changes, not the risk that chain ladder is the wrong model.

THE METHOD
    Step 1. How erratic each lag has been, over the n years used in f(j):

                          sum of C(i, j) x ( C(i, j+1) / C(i, j) - f(j) )^2
            sigma2(j) =  ---------------------------------------------------
                                               n - 1

            With one year (always so at the last lag), use Mack's rule, where
            a = sigma2(j-2) and b = sigma2(j-1):

                sigma2(j) = min( b^2 / a, a, b )

    Step 2. Two errors, built up lag by lag from each year's latest known value.
            C is the projected value and S(j) is the sum on the bottom of f(j).

            Process error (the future is random):
                P(i, j+1) = f(j)^2 x P(i, j) + sigma2(j) x C(i, j)

            Estimation error (the factors are themselves estimates):
                E(i, j+1) = f(j)^2 x E(i, j) + C(i, j)^2 x sigma2(j) / S(j)

            Standard error(i) = square root of ( P + E ) at the last lag

            Unrolling these gives exactly Theorem 3. Building up lag by lag
            avoids dividing by a projected value, which can be zero.

    Step 3. The total. Process errors add up, as the years are independent.
            Estimation errors move together, as the years share the same f(j):

                E(total, j+1) = f(j)^2 x E(total, j) + (sum of C(i, j))^2 x sigma2(j) / S(j)

            with the sum over the years still developing at lag j.

    Step 4. The range. A lognormal with mean R (the reserve) and that standard
            error, which cannot go below zero:

                s^2  = ln( 1 + (SE / R)^2 )
                m    = ln( R ) - s^2 / 2
                low  = exp( m - z x s )        high = exp( m + z x s )

            z = 1.2816 for 80% (the likely range, Mack's own example) and
            1.9600 for 95% (the wide range).

A NUMBER TO CHECK
    The sample triangle gives a standard error of 2,447,094.86, as published
    for R's MackChainLadder(GenIns, est.sigma = "Mack").

ADJUSTMENTS
    Excluded years are left out of n, sigma2(j), f(j) and S(j). A typed factor
    has no standard error, because it was not estimated from the data.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import NamedTuple

import numpy as np
import pandas as pd

from reserving.chain_ladder import ChainLadderResult

LIKELY = 0.80
WIDE = 0.95
# An error this small next to the reserve is floating point noise.
NEGLIGIBLE = 1e-9


class UncertaintyUnavailableError(ValueError):
    """Mack's assumptions cannot be applied to this reserve."""


class Range(NamedTuple):
    low: float
    high: float

    def position(self, amount: float) -> str:
        """Where an amount falls: "below", "inside" or "above"."""
        if amount < self.low:
            return "below"
        return "above" if amount > self.high else "inside"


@dataclass(frozen=True)
class Uncertainty:
    by_year: pd.DataFrame  # Reserve and the three errors, by accident year.
    sigma: pd.DataFrame  # One row per lag pair: what Step 1 produced.
    standard_error: float
    process_error: float
    estimation_error: float
    likely: Range | None
    wide: Range | None
    no_range: str | None  # Why there is an error but no range.


def mack(triangle: pd.DataFrame, result: ChainLadderResult) -> Uncertainty:
    """Measure the uncertainty in a reserve from chain_ladder.

    Exclusions are read from the result, so they cannot differ from the ones
    that produced its factors.
    """
    if result.adjustments.factors:
        raise UncertaintyUnavailableError(
            "Mack's method cannot measure the error in a typed factor, "
            "because it was not estimated from the data."
        )

    sigma = _estimate_sigma(triangle, result)
    factors = result.factors["Factor"]
    latest = result.summary["LatestLag"]
    completed = result.completed

    process = pd.Series(0.0, index=triangle.index)
    estimation = pd.Series(0.0, index=triangle.index)
    total_estimation = 0.0

    # Steps 2 and 3
    for lag in sigma.index:
        developing = latest.index[latest <= lag]
        if developing.empty:
            continue
        amount = completed.loc[developing, lag]
        growth = factors[lag] ** 2  # Carries the error so far on to the next lag.

        process[developing] *= growth
        estimation[developing] *= growth
        total_estimation *= growth
        if (amount == 0).all():
            continue  # Zero projects to zero with no new error.

        _check_lag_is_usable(amount, sigma.loc[lag], lag)
        variance = sigma.loc[lag, "SigmaSquared"]
        factor_variance = variance / sigma.loc[lag, "FromTotal"]

        process[developing] += variance * amount
        estimation[developing] += amount**2 * factor_variance
        total_estimation += amount.sum() ** 2 * factor_variance

    by_year = pd.DataFrame(
        {
            "Reserve": result.summary["Reserve"],
            "ProcessError": np.sqrt(process),
            "EstimationError": np.sqrt(estimation),
            "StandardError": np.sqrt(process + estimation),
        }
    )
    total_process = float(process.sum())
    standard_error = math.sqrt(total_process + total_estimation)
    likely, wide, no_range = _ranges(result.total_reserve, standard_error)

    return Uncertainty(
        by_year=by_year,
        sigma=sigma,
        standard_error=standard_error,
        process_error=math.sqrt(total_process),
        estimation_error=math.sqrt(total_estimation),
        likely=likely,
        wide=wide,
        no_range=no_range,
    )


def lognormal_range(reserve: float, standard_error: float, confidence: float) -> Range:
    """Step 4: the central `confidence` share of the matching lognormal."""
    spread = math.sqrt(math.log1p((standard_error / reserve) ** 2))
    middle = math.log(reserve) - spread**2 / 2
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    return Range(math.exp(middle - z * spread), math.exp(middle + z * spread))


def relative_error(reserve: float, standard_error: float) -> float | None:
    """The error as a share of the reserve. Meaningless unless the reserve is above zero."""
    return standard_error / reserve if reserve > 0 else None


def _estimate_sigma(triangle: pd.DataFrame, result: ChainLadderResult) -> pd.DataFrame:
    """Step 1, for every lag pair. What cannot be estimated is left as NaN."""
    rows = {}
    for lag in result.factors.index:
        before, after = triangle[lag], triangle[lag + 1]
        excluded = [year for year, at in result.adjustments.exclusions if at == lag]
        used = before.notna() & after.notna() & ~triangle.index.isin(excluded)
        before, after = before[used], after[used]

        # Assumption 3 needs a positive starting value. 0 to 0 tells us nothing,
        # so it is not counted. 0 to something, or a negative start, breaks it.
        broken = bool(((before < 0) | ((before == 0) & (after != 0))).any())
        positive = before > 0
        before, after = before[positive], after[positive]
        count = int(positive.sum())

        variance, estimated = np.nan, False
        if not broken and count > 1:
            misses = after / before - result.factors.loc[lag, "Factor"]
            variance = float((before * misses**2).sum() / (count - 1))
        elif not broken and count == 1 and lag - 2 in rows:
            a, b = rows[lag - 2]["SigmaSquared"], rows[lag - 1]["SigmaSquared"]
            if not (math.isnan(a) or math.isnan(b)):
                variance = min(b * b / a, a, b) if a > 0 else 0.0
                estimated = True

        rows[lag] = {
            "SigmaSquared": variance,
            "Observations": count,
            "Estimated": estimated,
            "FromTotal": float(before.sum()),
            "Broken": broken,
        }

    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("FromLag")


def _check_lag_is_usable(amount: pd.Series, sigma: pd.Series, lag: int) -> None:
    pair = f"lag {lag} to {lag + 1}"
    if (amount < 0).any():
        raise UncertaintyUnavailableError(
            f"A negative paid amount is projected over {pair}, "
            "and Mack's variance cannot be negative."
        )
    if sigma["Broken"]:
        raise UncertaintyUnavailableError(
            f"Development over {pair} starts from zero or below, "
            "which Mack's method cannot handle."
        )
    if math.isnan(sigma["SigmaSquared"]):
        raise UncertaintyUnavailableError(
            f"There is too little history over {pair} to measure how much development varies."
        )


def _ranges(reserve: float, error: float) -> tuple[Range | None, Range | None, str | None]:
    if error <= NEGLIGIBLE * max(1.0, abs(reserve)):
        return None, None, (
            "The past development used here shows no variation at all, so no range can be "
            "measured. That does not mean the reserve is certain."
        )
    if reserve <= 0:
        return None, None, "A lognormal range needs a reserve above zero."

    likely = lognormal_range(reserve, error, LIKELY)
    if not likely.low <= reserve <= likely.high:
        # An extreme error skews the lognormal until its own mean is outside it.
        return None, None, (
            "The standard error is so many times bigger than the reserve "
            "that a range would be meaningless."
        )
    return likely, lognormal_range(reserve, error, WIDE), None
